"""后台压缩（compaction）与旧删除区间可丢弃判定。

压缩做三件事：

1. 对*所有存活读者都已可见*（``seq <= safe_seq``，``safe_seq`` 取最老存活
   快照的 seq，无快照时为 INF_SEQ）的范围墓碑做交叠 / 相邻合并；
2. 把被这些墓碑覆盖、且对所有存活读者失效的点数据物理移除，并对剩余老
   数据按 key 折叠到最新版本；
3. 合并墓碑取 min(seq) 用于读可见性；物理移除则严格按碎片索引中每个键
   *实际*的覆盖 seq 判定，二者不能混用。

可丢弃判定在物理移除之后、基于压缩产物做出，因此重启后合并出的大区间
不可能误删重新插入的新值。
"""

from __future__ import annotations

from collections import defaultdict

from .memtable import Entry, Memtable
from .sstable import INF_SEQ, SSTable
from .tombstone import (
    RangeTombstone,
    build_fragment_index,
    coalesce_adjacent,
    covering_deletions,
)


def compact_tables_to_payload(
    sources: list[SSTable],
    safe_seq: int,
    memtables: list[Memtable] | None = None,
    outside_tables: list[SSTable] | None = None,
) -> tuple[list[Entry], list[RangeTombstone], int, set[RangeTombstone]]:
    """计算压缩产物，不涉及落盘。

    返回 ``(kept_entries, out_tombstones, max_replayed, droppable)``，
    其中 ``droppable`` 是本次合并产生、且满足可丢弃条件的墓碑集合。

    ``outside_tables`` 是*未参与本次压缩*的 SSTable（部分压缩时非空）。
    """
    memtables = memtables or []
    outside_tables = outside_tables or []

    # ---- 1. 墓碑按是否对所有存活读者可见分两类 ----
    raw_tombs: list[RangeTombstone] = []
    eligible: list[RangeTombstone] = []
    for sst in sources:
        for t in sst.tombstones:
            (eligible if t.seq <= safe_seq else raw_tombs).append(t)

    merged = coalesce_adjacent(eligible)
    max_replayed = max((t.seq for t in eligible), default=0)

    # 仅用 eligible 墓碑构建碎片索引：物理移除只允许由“全员可见”的删除驱动。
    # 必须保留*每个键实际*的最大覆盖 seq —— 合并墓碑上的 min-seq 只服务
    # 于读可见性，不能用于物理移除，否则跨碎片合并后会误删/漏删。
    points, fragments = build_fragment_index(eligible)

    def eligible_cover_max_seq(key: bytes) -> int:
        covering = covering_deletions(points, fragments, key)
        return max((seq for seq, _del in covering), default=0)

    # ---- 2. 汇总点数据并按 key 过滤 ----
    versions: dict[bytes, list[Entry]] = defaultdict(list)
    for sst in sources:
        for e in sst.entries:
            versions[e.key].append(e)

    kept: list[Entry] = []
    for key, ents in versions.items():
        ents.sort(key=lambda e: e.seq)
        young = [e for e in ents if e.seq > safe_seq]
        old = [e for e in ents if e.seq <= safe_seq]
        cover_seq = eligible_cover_max_seq(key)

        if cover_seq > 0:
            # 只移除“先于覆盖该键的删除”的版本（e.seq < cover_seq）。
            # cover_seq 来自碎片索引、是该键实际的删除时刻；不能用合并墓碑
            # 的 min-seq —— 跨碎片合并后不同键的删除时刻本来就不同。
            # 删除之后重新插入的版本（e.seq > cover_seq）必须保留。
            surviving = [e for e in old if e.seq > cover_seq]
        else:
            surviving = old
        old = surviving[-1:]  # 折叠到最新版本（可能是点墓碑）
        kept.extend(young)
        kept.extend(old)

    # ---- 3. 基于压缩产物判定哪些合并墓碑可丢弃 ----
    droppable: set[RangeTombstone] = set()
    out_tombs: list[RangeTombstone] = list(raw_tombs)

    # 丢弃判定需要看“全库可见墓碑”在合并区间每个键上的实际删除时刻：
    # 外部表可能持有构成同一合并区间的其他原始删除（部分压缩），memtable
    # 也可能有自己的删除碎片。
    global_visible_tombs = list(eligible)
    for sst in outside_tables:
        global_visible_tombs.extend(t for t in sst.tombstones if t.seq <= safe_seq)
    for m in memtables:
        global_visible_tombs.extend(t for t in m.range_tombstones if t.seq <= safe_seq)
    g_points, g_fragments = build_fragment_index(global_visible_tombs)

    def latest_visible_delete_seq(key: bytes) -> int:
        covering = covering_deletions(g_points, g_fragments, key)
        visible = [(s, d) for s, d in covering if s <= safe_seq]
        return max((s for s, _d in visible), default=0)

    # 全库（memtable + 外部表 + 压缩产物）中对存活读者可见的点数据
    global_visible_entries: list[Entry] = list(kept)
    for sst in outside_tables:
        global_visible_entries.extend(e for e in sst.entries if e.seq <= safe_seq)
    for m in memtables:
        for entries in m._rows.values():
            global_visible_entries.extend(e for e in entries if e.seq <= safe_seq)

    for t in merged:
        if _tomb_droppable(t, global_visible_entries, latest_visible_delete_seq):
            droppable.add(t)
        else:
            out_tombs.append(t)

    return kept, out_tombs, max_replayed, droppable


def _tomb_droppable(
    tomb: RangeTombstone,
    visible_entries: list[Entry],
    latest_visible_delete_seq,
) -> bool:
    """合并墓碑是否可丢弃。

    唯一判据（可直接证明）：全库不存在任何一个对存活读者可见的点数据 e，
    使得 e 落在墓碑跨度内、且 e.seq 严格小于该键上最新可见范围删除的 seq。
    满足时，任何存活读者在该跨度内都读不到“被此墓碑遮蔽”的值——要么数据
    已物理移除，要么数据比删除新（读路径上点数据胜出，本就不需要墓碑）。
    """
    for entry in visible_entries:
        if not (tomb.start <= entry.key < tomb.end):
            continue
        if entry.seq < latest_visible_delete_seq(entry.key):
            return False
    return True


def compact_tables(
    sources: list[SSTable],
    out_path: str,
    file_id: int,
    safe_seq: int,
    memtables: list[Memtable] | None = None,
    outside_tables: list[SSTable] | None = None,
) -> tuple[SSTable, set[RangeTombstone]]:
    """把 ``sources`` 压缩成一个新 SSTable 并落盘，返回 (表, 被丢弃墓碑集合)。

    ``safe_seq`` 为最老存活快照的 seq；没有存活快照时传 INF_SEQ。
    """
    kept, out_tombs, max_replayed, droppable = compact_tables_to_payload(
        sources,
        safe_seq=safe_seq,
        memtables=memtables,
        outside_tables=outside_tables,
    )
    sst = SSTable.write(
        out_path,
        file_id=file_id,
        entries=kept,
        tombstones=out_tombs,
        max_replayed_tomb_seq=max_replayed,
    )
    return sst, droppable


# ---------------------------------------------------------------------------
# 旧删除区间的可丢弃判定（全局视角，供运维 / 测试查询）
# ---------------------------------------------------------------------------

def can_discard(
    tomb: RangeTombstone,
    all_sstables: list[SSTable],
    memtables: list[Memtable],
    oldest_snapshot_seq: int | None,
) -> tuple[bool, str]:
    """判断一个*已落盘的合并墓碑*现在是否可以在下一轮压缩中丢弃。

    必须同时满足：

    (a) 它是压缩合并产生的墓碑（原始删除记录不得直接丢弃，保证审计 / 回放
        仍能分清每次删除）；
    (b) 它对所有存活读者可见：``tomb.seq <= safe_seq``，``safe_seq`` 取最老
        存活快照 seq，无快照取 INF_SEQ；
    (c) 全库（memtable + 所有 SSTable）不存在任何对存活读者可见、落在墓碑
        跨度内、且 seq 严格小于该键上*最新可见范围删除* seq 的点数据。

    (c) 与压缩期使用的是同一个谓词，区别只在数据来源。判定是逐键进行的，
    不使用合并墓碑的 min-seq：合并区间不同位置的删除时刻可能不同，min-seq
    只是读可见性的保守上界，拿它做遮蔽判定会在部分压缩后误判。
    """
    if not tomb.is_merged:
        return False, "原始范围删除记录不能丢弃"

    safe_seq = INF_SEQ if oldest_snapshot_seq is None else oldest_snapshot_seq
    if tomb.seq > safe_seq:
        return False, f"墓碑 seq={tomb.seq} 对最老快照 seq={safe_seq} 尚不可见"

    visible_tombs = [
        t
        for sst in all_sstables
        for t in sst.tombstones
        if t.seq <= safe_seq
    ]
    for m in memtables:
        visible_tombs.extend(t for t in m.range_tombstones if t.seq <= safe_seq)
    points, fragments = build_fragment_index(visible_tombs)

    def latest_visible_delete_seq(key: bytes) -> int:
        covering = covering_deletions(points, fragments, key)
        return max((s for s, _d in covering if s <= safe_seq), default=0)

    visible_entries: list[Entry] = []
    for sst in all_sstables:
        visible_entries.extend(e for e in sst.entries if e.seq <= safe_seq)
    for m in memtables:
        for entries in m._rows.values():
            visible_entries.extend(e for e in entries if e.seq <= safe_seq)

    for entry in visible_entries:
        if not (tomb.start <= entry.key < tomb.end):
            continue
        if entry.seq < latest_visible_delete_seq(entry.key):
            return (
                False,
                f"seq={entry.seq} 的点数据仍被该墓碑遮蔽，"
                f"该键最新可见删除 seq={latest_visible_delete_seq(entry.key)}",
            )

    return True, "所有可能被遮蔽的读视图都已失效，可丢弃"

"""范围墓碑（range tombstone）及其碎片索引。

一条范围墓碑记录一次范围删除操作：半开区间 ``[start, end)``、写入序号
``seq`` 以及删除操作的唯一编号 ``del_id``。

碎片索引把若干可能互相交叠的墓碑切成互不重叠的碎片，每个碎片登记覆盖它的
全部 (seq, del_id)，从而可以回答两个问题：

* 某个键被*哪几次*删除覆盖（del_id 维度）；
* 在某个快照序号下，其中哪些删除对该快照可见（seq 维度）。
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RangeTombstone:
    """一次范围删除。

    ``del_id == -1`` 表示它是压缩合并产生的派生墓碑，此时 ``merged_ids``
    记录它由哪些原始删除合并而来；否则 ``del_id`` 是原始删除编号。
    """

    start: bytes
    end: bytes  # 半开区间 [start, end)
    seq: int
    del_id: int
    merged_ids: tuple[int, ...] = ()

    @property
    def is_merged(self) -> bool:
        return self.del_id == -1

    def covers(self, key: bytes) -> bool:
        return self.start <= key < self.end


def build_fragment_index(
    tombstones: list[RangeTombstone],
) -> tuple[list[bytes], list[tuple[bytes, bytes, tuple[tuple[int, int], ...]]]]:
    """根据墓碑集合构建断点碎片索引。

    返回 ``(points, fragments)``：

    * ``points`` 是所有墓碑端点去重排序后的断点；
    * ``fragments[i] = (left, right, covering)`` 表示碎片 ``[left, right)``，
      ``covering`` 是覆盖该碎片的 ``(seq, del_id)`` 元组，按 seq 升序。
    """
    if not tombstones:
        return [], []

    points = sorted({b for t in tombstones for b in (t.start, t.end)})
    fragments: list[tuple[bytes, bytes, tuple[tuple[int, int], ...]]] = []
    for left, right in zip(points, points[1:]):
        covering = sorted(
            (t.seq, t.del_id)
            for t in tombstones
            if t.start <= left and t.end >= right
        )
        fragments.append((left, right, tuple(covering)))
    return points, fragments


def covering_deletions(
    points: list[bytes],
    fragments: list[tuple[bytes, bytes, tuple[tuple[int, int], ...]]],
    key: bytes,
) -> tuple[tuple[int, int], ...]:
    """返回覆盖 ``key`` 的全部 ``(seq, del_id)``（按 seq 升序）；未覆盖返回空元组。"""
    i = bisect_right(points, key) - 1
    if i < 0 or i >= len(fragments):
        return ()
    _left, _right, covering = fragments[i]
    return covering


def visible_deletion(
    covering: tuple[tuple[int, int], ...], snapshot_seq: int
) -> tuple[int, int] | None:
    """在覆盖集合里找对快照可见（seq <= snapshot_seq）的最新一次删除。

    返回 ``(seq, del_id)``；没有可见删除时返回 None。
    注意 seq 更大的未来删除必须跳过，不能让它污染老快照。
    """
    best: tuple[int, int] | None = None
    for seq, del_id in covering:
        if seq <= snapshot_seq:
            best = (seq, del_id)
        else:
            break  # covering 已按 seq 升序
    return best


def is_key_covered(
    points: list[bytes],
    fragments: list[tuple[bytes, bytes, tuple[tuple[int, int], ...]]],
    key: bytes,
) -> bool:
    """碎片中是否存在任意覆盖（不区分快照，供压缩期物理删除使用）。"""
    return bool(covering_deletions(points, fragments, key))


def coalesce_adjacent(
    tombstones: list[RangeTombstone],
) -> list[RangeTombstone]:
    """把交叠或首尾相接（adjacent）的墓碑合并为并集区间。

    合并墓碑的 ``seq`` 取所有输入 seq 的**最小值**，``merged_ids`` 汇总原始
    del_id。min-seq 是重启安全性的关键，见 compaction 模块与 README 的论证。
    """
    if not tombstones:
        return []

    ordered = sorted(tombstones, key=lambda t: (t.start, t.end))
    out: list[RangeTombstone] = []

    cur = ordered[0]
    cur_end = cur.end
    cur_min_seq = cur.seq
    cur_ids = set(cur.merged_ids) if cur.is_merged else {cur.del_id}

    for t in ordered[1:]:
        if t.start <= cur_end:  # 交叠，或 [..,b) 与 [b,..) 首尾相接
            if t.end > cur_end:
                cur_end = t.end
            if t.seq < cur_min_seq:
                cur_min_seq = t.seq
            if t.is_merged:
                cur_ids.update(t.merged_ids)
            else:
                cur_ids.add(t.del_id)
        else:
            out.append(
                RangeTombstone(cur.start, cur_end, cur_min_seq, -1, tuple(sorted(cur_ids)))
            )
            cur = t
            cur_end = t.end
            cur_min_seq = t.seq
            cur_ids = set(t.merged_ids) if t.is_merged else {t.del_id}

    out.append(
        RangeTombstone(cur.start, cur_end, cur_min_seq, -1, tuple(sorted(cur_ids)))
    )
    return out

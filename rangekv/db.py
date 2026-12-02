"""数据库主体：WAL + memtable + SSTable 的 LSM 风格有序键值库。

读视图由全局单调递增的 ``seq`` 决定：

* 每个快照冻结一个 seq，读路径只接受 ``seq <= 快照seq`` 的版本；
* 点数据与范围墓碑分别比较，范围墓碑再按“覆盖该键的最新一次可见删除”判定；
* 压缩/丢弃决策只能基于*最老存活快照*的 seq（safe_seq），任何更新的读者
  都可能仍需要被遮蔽的老版本。
"""

from __future__ import annotations

import json
import os

from .compaction import can_discard, compact_tables_to_payload
from .memtable import Memtable
from .sstable import INF_SEQ, SSTable
from .tombstone import RangeTombstone, visible_deletion

WAL_NAME = "wal.log"
MANIFEST_NAME = "CURRENT"
SST_PREFIX = "sst_"
SST_SUFFIX = ".jsonl"


class KeyNotFound(KeyError):
    """快照视图下该键不存在（从未写入、被点删或被范围删除）。"""


class Snapshot:
    """冻结的读视图，建议配合 with 使用；也可手动 close 释放。"""

    __slots__ = ("seq", "_db", "closed")

    def __init__(self, db: "DB", seq: int) -> None:
        self._db = db
        self.seq = seq
        self.closed = False

    def get(self, key: bytes) -> bytes:
        status, _seq, payload = self._db._read(key, self.seq)
        if status != "value":
            raise KeyNotFound(key)
        return payload

    def get_or_none(self, key: bytes) -> bytes | None:
        status, _seq, payload = self._db._read(key, self.seq)
        return payload if status == "value" else None

    def scan(self, start: bytes, end: bytes | None = None) -> list[tuple[bytes, bytes]]:
        return self._db._scan(start, end, self.seq)

    def status(self, key: bytes) -> tuple[str, int]:
        """返回 (状态, seq)，状态为 value / point-deleted / range-deleted / absent。"""
        status, seq, _payload = self._db._read(key, self.seq)
        return status, seq

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._db._release(self)

    def __enter__(self) -> "Snapshot":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class DB:
    def __init__(self, path: str) -> None:
        self.path = path
        self.last_seq = 0
        self.next_file_id = 1
        self.next_del_id = 1
        self.mem = Memtable()
        self.tables: list[SSTable] = []
        self.snapshots: set[Snapshot] = set()
        self._wal = None

    # ------------------------------------------------------------------ 打开
    @staticmethod
    def open(path: str) -> "DB":
        os.makedirs(path, exist_ok=True)
        db = DB(path)
        manifest = os.path.join(path, MANIFEST_NAME)
        if os.path.exists(manifest):
            with open(manifest, encoding="utf-8") as f:
                meta = json.load(f)
            db.last_seq = meta["last_seq"]
            db.next_file_id = meta["next_file_id"]
            db.next_del_id = meta["next_del_id"]
            for fid in meta["files"]:
                db.tables.append(
                    SSTable.load(os.path.join(path, f"{SST_PREFIX}{fid}{SST_SUFFIX}"))
                )

        wal_path = os.path.join(path, WAL_NAME)
        if os.path.exists(wal_path):
            db._replay_wal(wal_path)
        db._wal = open(wal_path, "a", encoding="utf-8")
        return db

    def _replay_wal(self, wal_path: str) -> None:
        """重启回放：WAL 中的写重新灌入 memtable，seq/del_id 取已见最大值。"""
        with open(wal_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    break  # 末尾半行（崩溃残留），忽略
                if rec["s"] > self.last_seq:
                    self.last_seq = rec["s"]
                if rec["t"] == "p":
                    self.mem.put(
                        bytes.fromhex(rec["k"]),
                        rec["s"],
                        None if rec["v"] is None else bytes.fromhex(rec["v"]),
                    )
                else:
                    if rec["d"] >= self.next_del_id:
                        self.next_del_id = rec["d"] + 1
                    self.mem.delete_range(
                        RangeTombstone(
                            bytes.fromhex(rec["a"]),
                            bytes.fromhex(rec["b"]),
                            rec["s"],
                            rec["d"],
                        )
                    )

    # ------------------------------------------------------------------ 写入
    def _alloc_seq(self) -> int:
        self.last_seq += 1
        return self.last_seq

    def _wal_append(self, rec: dict) -> None:
        self._wal.write(json.dumps(rec) + "\n")
        self._wal.flush()

    def put(self, key: bytes, value: bytes) -> int:
        self._check_bytes("key", key)
        self._check_bytes("value", value)
        seq = self._alloc_seq()
        self._wal_append(
            {"t": "p", "k": key.hex(), "s": seq, "v": value.hex()}
        )
        self.mem.put(key, seq, value)
        return seq

    def delete(self, key: bytes) -> int:
        self._check_bytes("key", key)
        seq = self._alloc_seq()
        self._wal_append({"t": "p", "k": key.hex(), "s": seq, "v": None})
        self.mem.put(key, seq, None)
        return seq

    def delete_range(self, start: bytes, end: bytes) -> tuple[int, int]:
        self._check_bytes("start", start)
        self._check_bytes("end", end)
        if not start < end:
            raise ValueError("范围删除要求半开区间 start < end")
        seq = self._alloc_seq()
        del_id = self.next_del_id
        self.next_del_id += 1
        self._wal_append(
            {
                "t": "r",
                "a": start.hex(),
                "b": end.hex(),
                "s": seq,
                "d": del_id,
            }
        )
        self.mem.delete_range(RangeTombstone(start, end, seq, del_id))
        return seq, del_id

    @staticmethod
    def _check_bytes(name: str, value) -> None:
        if not isinstance(value, bytes):
            raise TypeError(f"{name} 必须是 bytes")

    # ------------------------------------------------------------------ 读取
    def _sources(self):
        """从新到旧：memtable 在前，SSTable 按 id 逆序。"""
        return [self.mem] + list(reversed(self.tables))

    def _read(self, key: bytes, snapshot_seq: int):
        """返回 (status, seq, payload)；absent 时 seq/payload 为 None。

        点版本与范围删除是两条独立的版本链，必须分别取“快照可见的最新者”
        再比较 seq：谁更新谁说了算（点墓碑优先于更老的范围删除，反之亦然）。
        """
        # 1) 最新可见点版本（新源优先；新源没有更老版本时继续向旧源找）
        best_point = None
        for src in self._sources():
            entry = src.get_point(key, snapshot_seq)
            if entry is not None:
                best_point = entry
                break

        # 2) 最新可见范围删除（跨所有源比较）
        best_range = None
        for src in self._sources():
            visible = visible_deletion(src.covering(key), snapshot_seq)
            if visible is not None and (best_range is None or visible[0] > best_range[0]):
                best_range = visible

        if best_point is not None and (best_range is None or best_point.seq > best_range[0]):
            if best_point.is_tombstone:
                return "point-deleted", best_point.seq, None
            return "value", best_point.seq, best_point.value
        if best_range is not None:
            return "range-deleted", best_range[0], best_range[1]
        return "absent", None, None

    def get(self, key: bytes) -> bytes:
        status, _seq, payload = self._read(key, self.last_seq)
        if status != "value":
            raise KeyNotFound(key)
        return payload

    def get_or_none(self, key: bytes) -> bytes | None:
        status, _seq, payload = self._read(key, self.last_seq)
        return payload if status == "value" else None

    def _scan(self, start: bytes, end: bytes | None, snapshot_seq: int):
        keys: set[bytes] = set()
        for src in self._sources():
            for entry in src.iter_scan(start, end):
                keys.add(entry.key)
        out: list[tuple[bytes, bytes]] = []
        for key in sorted(keys):
            status, _seq, payload = self._read(key, snapshot_seq)
            if status == "value":
                out.append((key, payload))
        return out

    def scan(self, start: bytes, end: bytes | None = None) -> list[tuple[bytes, bytes]]:
        return self._scan(start, end, self.last_seq)

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> Snapshot:
        snap = Snapshot(self, self.last_seq)
        self.snapshots.add(snap)
        return snap

    def _release(self, snap: Snapshot) -> None:
        self.snapshots.discard(snap)

    @property
    def oldest_snapshot_seq(self) -> int | None:
        if not self.snapshots:
            return None
        return min(s.seq for s in self.snapshots)

    # --------------------------------------------------------- flush / compact
    def _sst_path(self, file_id: int) -> str:
        return os.path.join(self.path, f"{SST_PREFIX}{file_id}{SST_SUFFIX}")

    def _persist_manifest(self) -> None:
        meta = {
            "last_seq": self.last_seq,
            "next_file_id": self.next_file_id,
            "next_del_id": self.next_del_id,
            "files": [t.file_id for t in self.tables],
        }
        target = os.path.join(self.path, MANIFEST_NAME)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)

    def flush(self) -> SSTable | None:
        if self.mem.is_empty:
            return None
        file_id = self.next_file_id
        self.next_file_id += 1
        sst = SSTable.write(
            self._sst_path(file_id),
            file_id=file_id,
            entries=self.mem.all_entries(),
            tombstones=list(self.mem.range_tombstones),
        )
        self.tables.append(sst)
        # 切换 WAL：memtable 已整体落盘
        self._wal.close()
        os.remove(os.path.join(self.path, WAL_NAME))
        self.mem = Memtable()
        self._wal = open(os.path.join(self.path, WAL_NAME), "a", encoding="utf-8")
        self._persist_manifest()
        return sst

    def compact(self, selected_ids: list[int] | None = None) -> SSTable | None:
        """压缩指定 SSTable（默认全部）。会先 flush 当前 memtable。"""
        self.flush()  # memtable 为空时是 no-op
        if not self.tables:
            return None

        if selected_ids is None:
            sources = list(self.tables)
        else:
            wanted = set(selected_ids)
            sources = [t for t in self.tables if t.file_id in wanted]
            if not sources:
                raise ValueError(f"没有找到指定的 SSTable: {selected_ids}")

        safe_seq = self.oldest_snapshot_seq
        safe = INF_SEQ if safe_seq is None else safe_seq

        source_ids = {t.file_id for t in sources}
        outside = [t for t in self.tables if t.file_id not in source_ids]
        entries, tombstones, max_replayed, _dropped = compact_tables_to_payload(
            sources,
            safe_seq=safe,
            memtables=[self.mem],
            outside_tables=outside,
        )

        old_paths = {t.path for t in sources}
        old_ids = {t.file_id for t in sources}
        remaining = [t for t in self.tables if t.file_id not in old_ids]

        new_sst = None
        if entries or tombstones:
            out_id = self.next_file_id
            self.next_file_id += 1
            new_sst = SSTable.write(
                self._sst_path(out_id),
                file_id=out_id,
                entries=entries,
                tombstones=tombstones,
                max_replayed_tomb_seq=max_replayed,
            )
            remaining.append(new_sst)

        remaining.sort(key=lambda t: t.file_id)
        self.tables = remaining
        for p in old_paths:
            os.remove(p)
        self._persist_manifest()
        return new_sst

    # ----------------------------------------------------------- 检查/可丢弃
    def can_discard(self, tomb: RangeTombstone) -> tuple[bool, str]:
        return can_discard(
            tomb, self.tables, [self.mem], self.oldest_snapshot_seq
        )

    def list_tombstones(self) -> list[tuple[int, RangeTombstone, int]]:
        """返回 [(sst_file_id, tombstone, max_replayed_tomb_seq), ...]。"""
        out = []
        for sst in self.tables:
            for t in sst.tombstones:
                out.append((sst.file_id, t, sst.max_replayed_tomb_seq))
        return out

    def table_infos(self) -> list[dict]:
        return [
            {
                "file_id": t.file_id,
                "entries": len(t.entries),
                "ranges": len(t.tombstones),
                "min_seq": t.min_seq,
                "max_seq": t.max_seq,
                "max_replayed_tomb_seq": t.max_replayed_tomb_seq,
            }
            for t in self.tables
        ]

    def close(self) -> None:
        self._wal.flush()
        self._wal.close()
        self._persist_manifest()

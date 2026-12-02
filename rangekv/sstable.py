"""磁盘上的有序表（SSTable）。

文件格式为 JSONL：第一行是 header，随后每条点数据 / 范围墓碑各占一行。
字节串以 hex 编码；点删除的 value 为 null。

教学实现把文件整体加载进内存，并按 key 排好序（真实系统里这里会换成
稀疏索引 + 块/布隆过滤器），但读路径的可见性判断与真实 LSM 完全一致。
"""

from __future__ import annotations

import json
import os
from bisect import bisect_left
from dataclasses import dataclass

from .memtable import Entry
from .tombstone import (
    RangeTombstone,
    build_fragment_index,
    covering_deletions,
)

# 没有存活快照时使用的内部无穷大上界（seq 从 1 起，远小于该值即可）
INF_SEQ = 1 << 62


@dataclass
class SSTable:
    path: str
    file_id: int
    # 全部条目（点 + 墓碑）涉及的 seq 范围
    min_seq: int
    max_seq: int
    # 仅点数据的 seq 范围（没有点数据时为 None）
    min_data_seq: int | None
    max_data_seq: int | None
    # 压缩期回放（物理移除）过的墓碑最大 seq；普通 flush 产出为 0
    max_replayed_tomb_seq: int
    entries: list[Entry]            # 按 (key, seq) 排序
    tombstones: list[RangeTombstone]
    _key_index: list[tuple[bytes, int, int]]  # (key, start, end) 到 entries 的切片
    _points: list
    _fragments: list

    # ---------- 落盘 / 加载 ----------
    @staticmethod
    def write(
        path: str,
        file_id: int,
        entries: list[Entry],
        tombstones: list[RangeTombstone],
        max_replayed_tomb_seq: int = 0,
    ) -> "SSTable":
        entries = sorted(entries, key=lambda e: (e.key, e.seq))

        data_seqs = [e.seq for e in entries]
        all_seqs = data_seqs + [t.seq for t in tombstones]
        if not all_seqs:
            raise ValueError("refusing to write an empty SSTable")

        header = {
            "kind": "rangekv-sstable",
            "file_id": file_id,
            "min_seq": min(all_seqs),
            "max_seq": max(all_seqs),
            "min_data_seq": min(data_seqs) if data_seqs else None,
            "max_data_seq": max(data_seqs) if data_seqs else None,
            "max_replayed_tomb_seq": max_replayed_tomb_seq,
            "entry_count": len(entries),
            "range_count": len(tombstones),
        }

        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for e in entries:
                f.write(
                    json.dumps(
                        {
                            "t": "p",
                            "k": e.key.hex(),
                            "s": e.seq,
                            "v": None if e.value is None else e.value.hex(),
                        }
                    )
                    + "\n"
                )
            for t in tombstones:
                f.write(
                    json.dumps(
                        {
                            "t": "r",
                            "a": t.start.hex(),
                            "b": t.end.hex(),
                            "s": t.seq,
                            "d": t.del_id,
                            "m": list(t.merged_ids),
                        }
                    )
                    + "\n"
                )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return SSTable.load(path)

    @staticmethod
    def load(path: str) -> "SSTable":
        with open(path, encoding="utf-8") as f:
            header = json.loads(f.readline())
            entries: list[Entry] = []
            tombstones: list[RangeTombstone] = []
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["t"] == "p":
                    entries.append(
                        Entry(
                            key=bytes.fromhex(rec["k"]),
                            seq=rec["s"],
                            value=None if rec["v"] is None else bytes.fromhex(rec["v"]),
                        )
                    )
                else:
                    tombstones.append(
                        RangeTombstone(
                            start=bytes.fromhex(rec["a"]),
                            end=bytes.fromhex(rec["b"]),
                            seq=rec["s"],
                            del_id=rec["d"],
                            merged_ids=tuple(rec["m"]),
                        )
                    )

        # 按 key 建立切片索引
        key_index: list[tuple[bytes, int, int]] = []
        i = 0
        while i < len(entries):
            j = i + 1
            while j < len(entries) and entries[j].key == entries[i].key:
                j += 1
            key_index.append((entries[i].key, i, j))
            i = j

        points, fragments = build_fragment_index(tombstones)
        return SSTable(
            path=path,
            file_id=header["file_id"],
            min_seq=header["min_seq"],
            max_seq=header["max_seq"],
            min_data_seq=header["min_data_seq"],
            max_data_seq=header["max_data_seq"],
            max_replayed_tomb_seq=header["max_replayed_tomb_seq"],
            entries=entries,
            tombstones=tombstones,
            _key_index=key_index,
            _points=points,
            _fragments=fragments,
        )

    # ---------- 读路径 ----------
    def get_point(self, key: bytes, snapshot_seq: int) -> Entry | None:
        keys = [row[0] for row in self._key_index]
        pos = bisect_left(keys, key)
        if pos >= len(self._key_index) or self._key_index[pos][0] != key:
            return None
        _, lo, hi = self._key_index[pos]
        versions = self.entries[lo:hi]  # 按 seq 升序
        idx = bisect_left(versions, snapshot_seq + 1, key=lambda e: e.seq) - 1
        if idx < 0:
            return None
        return versions[idx]

    def covering(self, key: bytes) -> tuple[tuple[int, int], ...]:
        return covering_deletions(self._points, self._fragments, key)

    def iter_scan(self, start: bytes, end: bytes | None):
        for key, lo, hi in self._key_index:
            if key < start or (end is not None and key >= end):
                continue
            for entry in self.entries[lo:hi]:
                yield entry

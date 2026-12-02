"""内存表（memtable）：写入先落 WAL 再进内存，按 key 维护多版本列表。"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

from .tombstone import (
    RangeTombstone,
    build_fragment_index,
    covering_deletions,
)


@dataclass(frozen=True, slots=True)
class Entry:
    """一条点数据。value is None 表示点删除墓碑。"""

    key: bytes
    seq: int
    value: bytes | None

    @property
    def is_tombstone(self) -> bool:
        return self.value is None


class Memtable:
    def __init__(self) -> None:
        # key -> 按 seq 升序的版本列表
        self._rows: dict[bytes, list[Entry]] = {}
        self._ranges: list[RangeTombstone] = []
        # 惰性重建的碎片索引
        self._points: list[bytes] | None = None
        self._fragments = None

    # ---- 写入 ----
    def put(self, key: bytes, seq: int, value: bytes | None) -> None:
        self._rows.setdefault(key, []).append(Entry(key, seq, value))

    def delete_range(self, tomb: RangeTombstone) -> None:
        self._ranges.append(tomb)
        self._points = None
        self._fragments = None

    # ---- 属性 ----
    @property
    def range_tombstones(self) -> list[RangeTombstone]:
        return self._ranges

    @property
    def is_empty(self) -> bool:
        return not self._rows and not self._ranges

    @property
    def min_seq(self) -> int | None:
        seqs = [e.seq for entries in self._rows.values() for e in entries]
        seqs.extend(t.seq for t in self._ranges)
        return min(seqs) if seqs else None

    @property
    def max_seq(self) -> int | None:
        seqs = [e.seq for entries in self._rows.values() for e in entries]
        seqs.extend(t.seq for t in self._ranges)
        return max(seqs) if seqs else None

    def _ensure_index(self) -> None:
        if self._points is None:
            self._points, self._fragments = build_fragment_index(self._ranges)

    # ---- 读取 ----
    def get_point(self, key: bytes, snapshot_seq: int) -> Entry | None:
        entries = self._rows.get(key)
        if not entries:
            return None
        # 列表按 seq 升序，找最后一个 seq <= snapshot_seq
        idx = bisect_left(entries, snapshot_seq + 1, key=lambda e: e.seq) - 1
        if idx < 0:
            return None
        return entries[idx]

    def covering(self, key: bytes) -> tuple[tuple[int, int], ...]:
        self._ensure_index()
        return covering_deletions(self._points or [], self._fragments or [], key)

    def iter_scan(self, start: bytes, end: bytes | None):
        """按 key 排序产出落在 [start, end)（end=None 表示无上限）的点数据。"""
        for key in sorted(self._rows):
            if key < start or (end is not None and key >= end):
                continue
            for entry in self._rows[key]:
                yield entry

    def all_entries(self) -> list[Entry]:
        out: list[Entry] = []
        for key in sorted(self._rows):
            out.extend(self._rows[key])
        return out

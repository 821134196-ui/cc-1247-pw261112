"""支持范围删除的有序键值库（教学级 LSM 实现）。"""

from .compaction import can_discard, compact_tables, compact_tables_to_payload
from .db import DB, KeyNotFound, Snapshot
from .memtable import Entry, Memtable
from .sstable import INF_SEQ, SSTable
from .tombstone import (
    RangeTombstone,
    build_fragment_index,
    coalesce_adjacent,
    covering_deletions,
    visible_deletion,
)

__all__ = [
    "DB",
    "Snapshot",
    "KeyNotFound",
    "Entry",
    "Memtable",
    "SSTable",
    "INF_SEQ",
    "RangeTombstone",
    "build_fragment_index",
    "coalesce_adjacent",
    "covering_deletions",
    "visible_deletion",
    "can_discard",
    "compact_tables",
    "compact_tables_to_payload",
]

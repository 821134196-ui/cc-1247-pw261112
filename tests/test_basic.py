"""核心场景测试：冻结读视图、交叠删除、部分压缩回放、重启、可丢弃条件。"""

from __future__ import annotations

import os
import tempfile
import unittest

from rangekv import (
    DB,
    KeyNotFound,
    RangeTombstone,
    build_fragment_index,
    can_discard,
    coalesce_adjacent,
    covering_deletions,
)


def k(n: int) -> bytes:
    return f"k{n:03d}".encode()


def missing(status: str) -> bool:
    """range-deleted（墓碑仍在）与 absent（墓碑已回收）对 get 等价：键不存在。"""
    return status in ("range-deleted", "absent")


class FrozenReadViewTest(unittest.TestCase):
    def test_snapshot_sees_original_value(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(1), b"v1")
            snap = db.snapshot()
            db.put(k(1), b"v2")
            db.delete(k(2))
            db.put(k(3), b"v3")

            self.assertEqual(snap.get(k(1)), b"v1")          # 老快照读原值
            self.assertEqual(db.get(k(1)), b"v2")            # 新读看新值
            self.assertIsNone(snap.get_or_none(k(3)))        # 快照之后的写不可见
            self.assertEqual(db.get(k(3)), b"v3")
            with self.assertRaises(KeyNotFound):
                snap.get(k(2))  # 快照里本来就没有
            db.close()

    def test_snapshot_survives_range_delete_and_compaction(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            for i in range(1, 6):
                db.put(k(i), f"old{i}".encode())
            snap = db.snapshot()

            db.delete_range(k(2), k(5))  # 删除 k2,k3,k4
            db.flush()
            db.compact()  # 物理移除被覆盖的老数据

            # 老快照仍然读到原值
            for i in range(1, 6):
                self.assertEqual(snap.get(k(i)), f"old{i}".encode())
            # 新读视图：k1 还在，k2..k4 被范围删除，k5 不受影响
            self.assertEqual(db.get(k(1)), b"old1")
            for i in range(2, 5):
                self.assertEqual(db._read(k(i), db.last_seq)[0], "range-deleted")
            self.assertEqual(db.get(k(5)), b"old5")
            db.close()


class ReinsertAfterDeleteTest(unittest.TestCase):
    def test_reinserted_key_visible_and_survives_restart(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(1), b"a")
            db.put(k(2), b"b")
            db.delete_range(k(1), k(3))
            db.put(k(1), b"c")  # 删除后新插入
            db.flush()
            db.compact()

            self.assertEqual(db.get(k(1)), b"c")
            self.assertTrue(missing(db._read(k(2), db.last_seq)[0]))

            db.close()
            db = DB.open(d)  # 重启：合并后的大区间不能误删新值
            self.assertEqual(db.get(k(1)), b"c")
            self.assertTrue(missing(db._read(k(2), db.last_seq)[0]))
            db.close()


class CrossFragmentMergeTest(unittest.TestCase):
    def test_min_seq_merged_range_does_not_kill_new_value_in_other_fragment(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(2), b"old2")
            db.put(k(10), b"old10")
            db.flush()
            db.delete_range(k(1), k(5))    # 较早删除，覆盖 k2
            db.delete_range(k(5), k(12))   # 相邻 -> 合并 [k1,k12)，min-seq 取较早者
            db.put(k(10), b"new10")        # 晚于覆盖 k10 的那次删除，必须保留
            db.flush()
            db.compact()

            self.assertIsNone(db.get_or_none(k(2)))   # 先于删除 -> 不存在
            self.assertEqual(db.get(k(10)), b"new10")  # 跨碎片新值不被 min-seq 误杀

            db.close()
            db = DB.open(d)  # 重启后同样成立
            self.assertIsNone(db.get_or_none(k(2)))
            self.assertEqual(db.get(k(10)), b"new10")
            db.close()


class OverlappingDeletesTest(unittest.TestCase):
    def test_fragment_index_identifies_each_covering_delete(self):
        t1 = RangeTombstone(k(2), k(6), seq=10, del_id=101)
        t2 = RangeTombstone(k(4), k(8), seq=20, del_id=102)
        points, fragments = build_fragment_index([t1, t2])

        # k3 只被删除 101 覆盖
        self.assertEqual(covering_deletions(points, fragments, k(3)), ((10, 101),))
        # k5 被两次删除覆盖，且能分清各自的 del_id
        self.assertEqual(
            covering_deletions(points, fragments, k(5)),
            ((10, 101), (20, 102)),
        )
        # k7 只被删除 102 覆盖；k1 / k9 不受任何删除影响
        self.assertEqual(covering_deletions(points, fragments, k(7)), ((20, 102),))
        self.assertEqual(covering_deletions(points, fragments, k(1)), ())
        self.assertEqual(covering_deletions(points, fragments, k(9)), ())

    def test_future_overlapping_delete_invisible_to_old_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(5), b"x")
            snap = db.snapshot()
            db.delete_range(k(1), k(9))  # 快照之后的大范围删除
            self.assertEqual(snap.get(k(5)), b"x")
            self.assertEqual(db._read(k(5), db.last_seq)[0], "range-deleted")
            db.close()

    def test_coalesce_takes_min_seq_and_union_range(self):
        t1 = RangeTombstone(k(1), k(4), seq=10, del_id=1)
        t2 = RangeTombstone(k(4), k(7), seq=20, del_id=2)  # 首尾相接
        t3 = RangeTombstone(k(3), k(9), seq=30, del_id=3)  # 交叠
        merged = coalesce_adjacent([t1, t2, t3])
        self.assertEqual(len(merged), 1)
        m = merged[0]
        self.assertEqual((m.start, m.end), (k(1), k(9)))
        self.assertEqual(m.seq, 10)  # min-seq
        self.assertEqual(m.merged_ids, (1, 2, 3))
        self.assertTrue(m.is_merged)


class MergeAndRestartTest(unittest.TestCase):
    def test_adjacent_ranges_merged_and_safe_after_restart(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(1), b"a")
            db.put(k(2), b"b")
            db.put(k(3), b"c")
            db.put(k(4), b"d")
            db.flush()

            db.delete_range(k(1), k(3))  # 第一次删除
            t1 = db.flush()
            db.delete_range(k(3), k(5))  # 相邻的第二次删除
            db.put(k(3), b"new")        # 删除后重新插入
            t2 = db.flush()

            # 部分压缩只处理第一张删除表 + 数据表：第一次删除与第二张表
            # （含相邻删除）在全局碎片上构成可合并区间，但外部表数据约束保留
            db.compact(selected_ids=[t.file_id for t in db.tables
                                     if t.file_id != t2.file_id])
            # 全量压缩：相邻区间在此合并为一个大区间
            db.compact()

            # 重新插入的 k3 必须可见；k1/k2/k4 不存在
            self.assertEqual(db.get(k(3)), b"new")
            for key in (k(1), k(2), k(4)):
                self.assertTrue(missing(db._read(key, db.last_seq)[0]))

            # 若墓碑尚未回收，其结构必须是两次删除合并的大区间（min-seq）
            for _f, tomb, _r in db.list_tombstones():
                if tomb.is_merged:
                    self.assertEqual((tomb.start, tomb.end), (k(1), k(5)))
                    self.assertEqual(tomb.merged_ids, (1, 2))

            db.close()
            db = DB.open(d)  # 重启
            self.assertEqual(db.get(k(3)), b"new")
            for key in (k(1), k(2), k(4)):
                self.assertTrue(missing(db._read(key, db.last_seq)[0]))
            # 重启后再次插入 k2，绝不能被旧的合并区间误删
            db.put(k(2), b"revived")
            self.assertEqual(db.get(k(2)), b"revived")
            db.close()

    def test_merged_range_reclaimed_without_snapshot_but_never_kills_new_value(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(1), b"a")
            db.put(k(2), b"b")
            db.put(k(3), b"c")
            db.put(k(4), b"d")
            db.flush()
            db.delete_range(k(1), k(3))
            db.flush()
            db.delete_range(k(3), k(5))
            db.put(k(3), b"new")  # 删除后重新插入
            db.flush()
            db.compact()  # 无快照：遮蔽数据已物理移除，墓碑可被回收

            # 可观察语义：k3 新值在；k1/k2/k4 不存在（range-deleted 或 absent 均可）
            self.assertEqual(db.get(k(3)), b"new")
            for key in (k(1), k(2), k(4)):
                self.assertTrue(missing(db._read(key, db.last_seq)[0]))

            # 重启后结论不变，且重新插入任何旧键都不会被历史区间误伤
            db.close()
            db = DB.open(d)
            self.assertEqual(db.get(k(3)), b"new")
            for key in (k(1), k(2), k(4)):
                self.assertTrue(missing(db._read(key, db.last_seq)[0]))
            for key in (k(1), k(2), k(4)):
                db.put(key, b"revived")
                self.assertEqual(db.get(key), b"revived")
            db.close()


class PartialCompactionReplayTest(unittest.TestCase):
    def test_compacting_subset_of_tables_keeps_reads_correct(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            # 表 A1：k1..k4 点数据
            db.put(k(1), b"a1")
            db.put(k(2), b"b1")
            db.put(k(4), b"d1")
            sst_a1 = db.flush()
            # 表 A2：范围删除 k1..k3（与 A1 一起被选中做部分压缩）
            db.delete_range(k(1), k(3))
            sst_a2 = db.flush()

            # 表 B1（更新，不在压缩集合内）：k3 新值，晚于 A 的删除
            db.put(k(3), b"c2")
            db.put(k(5), b"e2")
            sst_b1 = db.flush()
            # 表 B2：另一个范围删除 [k5,k7)，与 k3 错开
            db.delete_range(k(5), k(7))
            sst_b2 = db.flush()

            self.assertEqual(len(db.tables), 4)

            # 只压缩表 A1+A2（部分压缩），B1/B2 原样保留
            merged = db.compact(
                selected_ids=[sst_a1.file_id, sst_a2.file_id]
            )
            self.assertEqual(merged.file_id, db.tables[-1].file_id)
            self.assertEqual(len(db.tables), 3)  # 2 张压成 1 张 + B1/B2
            remaining_ids = {t.file_id for t in db.tables}
            self.assertIn(sst_b1.file_id, remaining_ids)
            self.assertIn(sst_b2.file_id, remaining_ids)

            # 跨未压缩表 B 与压缩表读：
            # k3 的新值在 B 中（seq 5），晚于 A 的删除（seq 4），不能被误伤；
            # k1/k2 被 A 的删除覆盖（无快照时墓碑可能被回收，get 表现为不存在）；
            # k5 被 B2 自己的删除覆盖
            self.assertEqual(db.get(k(3)), b"c2")
            self.assertIsNone(db.get_or_none(k(1)))
            self.assertIsNone(db.get_or_none(k(2)))
            self.assertTrue(missing(db._read(k(5), db.last_seq)[0]))

            # 再全量压缩 + 重启，结果保持一致
            db.compact()
            db.close()
            db = DB.open(d)
            self.assertEqual(db.get(k(3)), b"c2")
            self.assertIsNone(db.get_or_none(k(1)))
            self.assertIsNone(db.get_or_none(k(2)))
            self.assertTrue(missing(db._read(k(5), db.last_seq)[0]))
            db.close()


class DiscardConditionTest(unittest.TestCase):
    def test_can_discard_predicate_on_constructed_state(self):
        # 直接在谓词层验证可丢弃的充要条件，不依赖压缩产物的偶然保留
        from rangekv.compaction import can_discard
        from rangekv.memtable import Entry, Memtable
        from rangekv.sstable import SSTable

        with tempfile.TemporaryDirectory() as d:
            tomb = RangeTombstone(k(1), k(9), seq=5, del_id=-1, merged_ids=(1, 2))

            # 表 A：墓碑自身所在表，无点数据 → 可丢弃
            sst_empty = SSTable.write(
                os.path.join(d, "a.jsonl"), 1,
                entries=[Entry(k(99), 1, b"x")],  # 跨度外的数据不影响
                tombstones=[tomb],
            )
            ok, reason = can_discard(tomb, [sst_empty], [], None)
            self.assertTrue(ok, reason)

            # 表 B：跨度内有一个比删除新（seq 8 > 5）的可见数据 → 不需遮蔽
            sst_new = SSTable.write(
                os.path.join(d, "b.jsonl"), 2,
                entries=[Entry(k(2), 8, b"new")],
                tombstones=[],
            )
            ok, reason = can_discard(tomb, [sst_empty, sst_new], [], None)
            self.assertTrue(ok, reason)  # 新数据读路径上胜出，墓碑仍可丢

            # 表 C：跨度内有一个比删除旧（seq 3 < 5）的可见数据 → 仍需遮蔽
            sst_old = SSTable.write(
                os.path.join(d, "c.jsonl"), 3,
                entries=[Entry(k(2), 3, b"old")],
                tombstones=[],
            )
            ok, reason = can_discard(tomb, [sst_empty, sst_old], [], None)
            self.assertFalse(ok)
            self.assertIn("遮蔽", reason)

            # 原始（非合并）墓碑永远不可丢弃，即使没有任何遮蔽数据
            raw = RangeTombstone(k(1), k(9), seq=5, del_id=7)
            sst_raw = SSTable.write(
                os.path.join(d, "r.jsonl"), 4,
                entries=[Entry(k(50), 1, b"z")], tombstones=[raw],
            )
            ok, reason = can_discard(raw, [sst_raw], [], None)
            self.assertFalse(ok)
            self.assertIn("原始", reason)

    def test_end_to_end_discard_via_compaction(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(2), b"v")
            db.put(k(8), b"w")
            db.flush()
            db.delete_range(k(1), k(5))
            db.delete_range(k(5), k(9))  # 相邻，压缩时会合并
            db.flush()

            # 无快照全量压缩：被遮蔽老数据物理移除，合并墓碑随即满足丢弃
            # 条件并在同一轮回收（可观察行为：键不存在、无幽灵复活）
            db.compact()
            self.assertTrue(missing(db._read(k(8), db.last_seq)[0]))
            self.assertTrue(missing(db._read(k(2), db.last_seq)[0]))
            # 新插入不受任何历史区间影响
            db.put(k(2), b"fresh")
            self.assertEqual(db.get(k(2)), b"fresh")

            # 重启后依然成立
            db.close()
            db = DB.open(d)
            self.assertEqual(db.get(k(2)), b"fresh")
            self.assertTrue(missing(db._read(k(8), db.last_seq)[0]))
            db.close()

    def test_cannot_discard_when_uncompacted_table_holds_shadowed_data(self):
        # 部分压缩：墓碑所在表已压缩，但另一张表仍持有被它遮蔽的旧数据
        from rangekv.memtable import Entry
        from rangekv.sstable import SSTable

        with tempfile.TemporaryDirectory() as d:
            tomb = RangeTombstone(k(1), k(5), seq=2, del_id=-1, merged_ids=(1,))
            tomb_table = SSTable.write(
                os.path.join(d, "t.jsonl"), 1,
                entries=[Entry(k(99), 1, b"x")], tombstones=[tomb],
            )
            # 外部表：k2 的 seq1 旧值，先于删除 seq2 → 仍需墓碑遮蔽
            outside = SSTable.write(
                os.path.join(d, "o.jsonl"), 2,
                entries=[Entry(k(2), 1, b"z")], tombstones=[],
            )
            ok, reason = can_discard(tomb, [tomb_table, outside], [], None)
            self.assertFalse(ok)
            self.assertIn("遮蔽", reason)

            # 端到端佐证：该状态下读仍判定键不存在
            db = DB.open(os.path.join(d, "db"))
            db.put(k(2), b"z")
            db.flush()
            db.delete_range(k(1), k(5))
            dt = db.flush()
            db.compact(selected_ids=[dt.file_id])
            self.assertTrue(missing(db._read(k(2), db.last_seq)[0]))
            db.close()

    def test_cannot_discard_when_memtable_holds_old_write_in_span(self):
        from rangekv.memtable import Entry, Memtable
        from rangekv.sstable import SSTable

        with tempfile.TemporaryDirectory() as d:
            tomb = RangeTombstone(k(1), k(5), seq=5, del_id=-1, merged_ids=(1,))
            sst = SSTable.write(
                os.path.join(d, "t.jsonl"), 1,
                entries=[Entry(k(50), 1, b"x")], tombstones=[tomb],
            )
            # 空 memtable：可丢弃
            ok, _ = can_discard(tomb, [sst], [Memtable()], None)
            self.assertTrue(ok)

            # memtable 持有一个比删除旧、落在碎片上的写入：仍需遮蔽
            m = Memtable()
            m.put(k(2), seq=1, value=b"x")
            ok, reason = can_discard(tomb, [sst], [m], None)
            self.assertFalse(ok)
            self.assertIn("遮蔽", reason)


class ScanTest(unittest.TestCase):
    def test_scan_respects_range_tombstones_and_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            for i in range(1, 7):
                db.put(k(i), f"v{i}".encode())
            snap = db.snapshot()
            db.delete_range(k(2), k(5))
            db.flush()
            db.compact()
            got = [key for key, _v in db.scan(k(0), k(9))]
            self.assertEqual(got, [k(1), k(5), k(6)])
            # 老快照扫描仍看到全部
            got_snap = [key for key, _v in snap.scan(k(0), k(9))]
            self.assertEqual(got_snap, [k(i) for i in range(1, 7)])
            db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

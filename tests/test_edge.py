"""边界与持久化健壮性测试。"""

from __future__ import annotations

import os
import tempfile
import unittest

from rangekv import DB, KeyNotFound


def k(n: int) -> bytes:
    return f"k{n:03d}".encode()


class EdgeCaseTest(unittest.TestCase):
    def test_reject_invalid_range_and_types(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            with self.assertRaises(ValueError):
                db.delete_range(k(5), k(5))  # 空区间
            with self.assertRaises(ValueError):
                db.delete_range(k(9), k(1))  # 逆序
            with self.assertRaises(TypeError):
                db.put("str-key", b"v")  # 非 bytes
            with self.assertRaises(TypeError):
                db.delete_range(k(1), "str-end")
            db.close()

    def test_half_open_endpoint_not_deleted(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(3), b"edge")
            db.put(k(2), b"inside")
            db.delete_range(k(1), k(3))  # 不含 k3
            db.flush()
            db.compact()
            self.assertEqual(db.get(k(3)), b"edge")       # 端点键保留
            self.assertIsNone(db.get_or_none(k(2)))      # 区间内删除
            db.close()

    def test_compact_empty_db_is_noop(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            self.assertIsNone(db.compact())
            db.put(k(1), b"x")
            db.flush()
            db.delete_range(k(1), k(2))
            db.flush()
            db.compact()  # 数据被删、墓碑可回收 → 可能产生空结果，不应抛异常
            self.assertIsNone(db.get_or_none(k(1)))
            db.close()

    def test_torn_wal_tail_is_ignored_on_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(1), b"a")
            db.put(k(2), b"b")
            db.close()

            # 模拟崩溃：在 WAL 末尾追加一条不完整的记录
            wal = os.path.join(d, "wal.log")
            with open(wal, "a", encoding="utf-8") as f:
                f.write('{"t": "p", "k": "6b6b", "s": 99, "v":')  # 半行 JSON
            db = DB.open(d)  # 不应抛异常
            self.assertEqual(db.get(k(1)), b"a")
            self.assertEqual(db.get(k(2)), b"b")
            db.put(k(3), b"c")  # 恢复后仍可正常写
            self.assertEqual(db.get(k(3)), b"c")
            db.close()

    def test_get_missing_key_raises_and_snapshot_close_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            with self.assertRaises(KeyNotFound):
                db.get(k(7))
            snap = db.snapshot()
            snap.close()
            snap.close()  # 重复关闭安全
            db.close()

    def test_wal_replay_rebuilds_unflushed_writes(self):
        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)
            db.put(k(1), b"x")
            db.delete_range(k(2), k(4))
            db.put(k(5), b"z")
            # 不 flush 直接关闭重开：WAL 回放重建 memtable
            db.close()
            db = DB.open(d)
            self.assertEqual(db.get(k(1)), b"x")
            self.assertEqual(db.get(k(5)), b"z")
            self.assertIsNone(db.get_or_none(k(3)))
            # 回放后压缩 + 再重启，结果稳定
            db.flush()
            db.compact()
            db.close()
            db = DB.open(d)
            self.assertEqual(db.get(k(1)), b"x")
            self.assertIsNone(db.get_or_none(k(3)))
            db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

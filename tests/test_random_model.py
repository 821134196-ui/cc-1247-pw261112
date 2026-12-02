"""随机化模型测试：用一个朴素参考模型核对所有读结果，并穿插压缩与重启。"""

from __future__ import annotations

import random
import tempfile
import unittest

from rangekv import DB

N_KEYS = 12
N_OPS = 300
SEED = 20261202


def key(n: int) -> bytes:
    return f"key{n:02d}".encode()


def observable(status: str) -> str:
    """归一化读结果到可观察语义。

    range-deleted（墓碑仍在）与 absent（墓碑已被回收）对 get 而言等价：
    键都不存在。value / point-deleted 仍严格区分，以便核对点删除与遮蔽。
    """
    return "missing" if status in ("range-deleted", "absent") else status


class ReferenceModel:
    """朴素全内存模型：保存 (seq, kind, value) 历史，按快照 seq 回放。"""

    def __init__(self) -> None:
        self.history: list[tuple[int, str, bytes, object]] = []
        self.seq = 0

    def put(self, k: bytes, v: bytes) -> int:
        self.seq += 1
        self.history.append((self.seq, "put", k, v))
        return self.seq

    def delete(self, k: bytes) -> int:
        self.seq += 1
        self.history.append((self.seq, "del", k, None))
        return self.seq

    def delete_range(self, lo: int, hi: int) -> int:
        self.seq += 1
        self.history.append((self.seq, "range", None, (lo, hi)))  # 半开 [lo, hi)
        return self.seq

    def read(self, n: int, snap_seq: int):
        """返回 ('value', v) / ('point-deleted',) / ('range-deleted',) / ('absent',)。

        点版本与范围删除是两条独立版本链，各自取快照可见的最新者，再按 seq
        比较——谁更新谁说了算（与 DB 的读路径规则保持一致）。
        """
        latest_point = None
        latest_range = None
        for seq, kind, target, payload in self.history:
            if seq > snap_seq:
                break
            if kind in ("put", "del") and target == key(n):
                latest_point = (seq, kind, payload)
            elif kind == "range" and payload[0] <= n < payload[1]:
                latest_range = seq
        if latest_point is not None and (
            latest_range is None or latest_point[0] > latest_range
        ):
            if latest_point[1] == "put":
                return ("value", latest_point[2])
            return ("point-deleted",)
        if latest_range is not None:
            return ("range-deleted",)
        return ("absent",)


class RandomModelTest(unittest.TestCase):
    def test_random_ops_with_compaction_and_restart(self):
        rng = random.Random(SEED)
        model = ReferenceModel()
        held_snapshots: list = []  # (snap_seq, snapshot_obj)

        with tempfile.TemporaryDirectory() as d:
            db = DB.open(d)

            def check_all():
                for n in range(N_KEYS):
                    # 当前视图
                    ref = model.read(n, model.seq)
                    status, _s, payload = db._read(key(n), db.last_seq)
                    if ref[0] == "value":
                        self.assertEqual(observable(status), "value")
                        self.assertEqual(payload, ref[1])
                    else:
                        self.assertEqual(observable(status), observable(ref[0]))
                    # 每个存活快照视图
                    for snap_seq, snap in held_snapshots:
                        ref_s = model.read(n, snap_seq)
                        st_s, _s, p_s = db._read(key(n), snap.seq)
                        if ref_s[0] == "value":
                            self.assertEqual((observable(st_s), p_s), ("value", ref_s[1]))
                        else:
                            self.assertEqual(observable(st_s), observable(ref_s[0]))

            for op_i in range(N_OPS):
                op = rng.random()
                if op < 0.55:
                    n = rng.randrange(N_KEYS)
                    if rng.random() < 0.85:
                        v = f"val{op_i}".encode()
                        model.put(key(n), v)
                        db.put(key(n), v)
                    else:
                        model.delete(key(n))
                        db.delete(key(n))
                elif op < 0.8:
                    lo = rng.randrange(N_KEYS)
                    hi = rng.randrange(lo + 1, N_KEYS + 1)
                    model.delete_range(lo, hi)
                    db.delete_range(key(lo), key(hi))
                elif op < 0.88:
                    if held_snapshots:
                        _seq, snap = held_snapshots.pop(rng.randrange(len(held_snapshots)))
                        snap.close()
                    else:
                        seq = model.seq
                        held_snapshots.append((seq, db.snapshot()))
                elif op < 0.96:
                    db.flush()
                    db.compact()
                else:
                    # 重启：快照不跨进程存活，先释放
                    for _seq, snap in held_snapshots:
                        snap.close()
                    held_snapshots.clear()
                    db.close()
                    db = DB.open(d)

                if op_i % 17 == 0:
                    check_all()

            # 收尾：压缩、重启、最终全量核对
            for _seq, snap in held_snapshots:
                check_all()
                snap.close()
            held_snapshots.clear()
            db.flush()
            db.compact()
            check_all()
            db.close()

            db = DB.open(d)
            for n in range(N_KEYS):
                ref = model.read(n, model.seq)
                status, _s, payload = db._read(key(n), db.last_seq)
                if ref[0] == "value":
                    self.assertEqual((observable(status), payload), ("value", ref[1]))
                else:
                    self.assertEqual(observable(status), observable(ref[0]))

            # 重启后对全部键重新写入，任何旧墓碑都不能误伤新值
            for n in range(N_KEYS):
                db.put(key(n), b"after-restart")
            for n in range(N_KEYS):
                self.assertEqual(db.get(key(n)), b"after-restart")
            db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

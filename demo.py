"""端到端演示：范围删除、冻结读视图、相邻区间合并、重启安全与可丢弃判定。

运行：python3 demo.py（自动使用临时目录，结束即清理）
"""

from __future__ import annotations

import shutil
import tempfile

from rangekv import DB


def k(n: int) -> bytes:
    return f"k{n:03d}".encode()


def show(db: DB, label: str) -> None:
    print(f"\n--- {label} ---")
    for n in range(1, 8):
        status, seq, payload = db._read(k(n), db.last_seq)
        if status == "value":
            print(f"  {k(n).decode()} = {payload.decode():<6} (seq {seq})")
        else:
            print(f"  {k(n).decode()} : {status}")


def main() -> None:
    d = tempfile.mkdtemp(prefix="rangekv-demo-")
    try:
        db = DB.open(d)

        # 1) 初始写入并冻结一个读视图（保持打开，验证删除不影响老视图）
        for n in range(1, 7):
            db.put(k(n), f"v{n}".encode())
        frozen = db.snapshot()
        print(f"冻结快照 seq={frozen.seq}（删除期间持续存活）")

        # 2) 两次相邻的范围删除 + 删除后重新插入
        db.delete_range(k(2), k(4))   # 删除 k2,k3
        db.delete_range(k(4), k(6))   # 与上一个首尾相接，删除 k4,k5
        db.put(k(3), b"reinserted")   # 删除后新插入，必须可见
        db.flush()
        db.compact()  # 快照存活：原始删除受保护，不合并也不回收
        show(db, "快照存活时压缩（k3 重新插入可见，k2/k4/k5 被删）")

        # 3) 老快照仍读到删除前的原值
        print("\n--- 老快照视图（冻结，读原值）---")
        for n in range(1, 7):
            print(f"  {k(n).decode()} = {frozen.get(k(n)).decode()}")
        frozen.close()

        # 4) 快照释放后再次压缩：相邻删除区间在内部合并；若已无遮蔽需求则回收
        from rangekv import RangeTombstone, coalesce_adjacent
        merged_preview = coalesce_adjacent(
            [RangeTombstone(k(2), k(4), seq=7, del_id=1),
             RangeTombstone(k(4), k(6), seq=8, del_id=2)]
        )[0]
        print(
            "\n--- 相邻区间合并规则（coalesce_adjacent）---\n"
            f"  [k002,k004)#1 + [k004,k006)#2 -> "
            f"[{merged_preview.start.decode()},{merged_preview.end.decode()}) "
            f"seq={merged_preview.seq}(取min) 合并来源={merged_preview.merged_ids}"
        )
        db.compact()
        print("\n--- 快照释放、再次压缩后的落盘墓碑 ---")
        if db.list_tombstones():
            for fid, t, replayed in db.list_tombstones():
                ids = t.merged_ids if t.is_merged else (t.del_id,)
                kind = "合并墓碑" if t.is_merged else "原始墓碑"
                print(
                    f"  sst{fid}: [{t.start.decode()},{t.end.decode()}) "
                    f"seq={t.seq} {kind} 来源删除={ids} 回放max_seq={replayed}"
                )
        else:
            print("  遮蔽数据已全部物理移除，合并墓碑在同一轮满足条件并被回收")

        # 5) 可丢弃判定
        print("\n--- 可丢弃判定 ---")
        if db.list_tombstones():
            for _fid, t, _r in db.list_tombstones():
                ok, reason = db.can_discard(t)
                print(f"  墓碑 -> 可丢弃={ok}（{reason}）")
        else:
            print("  墓碑已在压缩中按判定条件回收（无残留遮蔽需求）")

        # 6) 重启：合并后的大区间不能误删更新值
        db.close()
        db = DB.open(d)
        print("\n--- 重启后 ---")
        print(f"  k3 = {db.get(k(3)).decode()}（重新插入值得以保留）")
        db.put(k(2), b"after-restart")
        print(f"  重启后新插入 k2 = {db.get(k(2)).decode()}（历史区间不会误伤）")
        db.close()
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    main()

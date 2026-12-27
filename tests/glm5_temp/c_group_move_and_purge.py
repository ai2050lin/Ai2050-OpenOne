# -*- coding: utf-8 -*-
"""C 组续删（干净通道）：把剩余 raw 文件移动到暂存区（同卷 rename，无快照），
再从暂存区逐个 os.remove 真删（实验验证：无快照、无回收站副本）。
用法: python c_group_move_and_purge.py move|delete
"""
import os, sys, time, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "c_group_delete_list_20261227.txt")
STG = os.path.join(HERE, "c_staging")
PROG = os.path.join(HERE, "c_group_phase2_progress.log")
G = 1024 ** 3

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(PROG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")

mode = sys.argv[1] if len(sys.argv) > 1 else "move"
files = [l.strip() for l in open(LIST, encoding="utf-8") if l.strip()]

if mode == "move":
    total = 0; moved = 0; missing = 0
    for i, f in enumerate(files, 1):
        if not os.path.exists(f):
            missing += 1; continue
        rel = os.path.relpath(f, r"D:\AI2050\Ai2050-OpenOne\tests\gpt5\result")
        dst = os.path.join(STG, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.rename(f, dst)  # 同卷 rename，瞬时
            moved += 1; total += os.path.getsize(dst)
        except OSError:
            try:
                shutil.move(f, dst); moved += 1; total += os.path.getsize(dst)
            except Exception as e:
                log(f"MOVE FAIL {f}: {e}")
        if i % 300 == 0:
            log(f"move 进度 {i}/{len(files)} 已移 {moved} 缺失 {missing} 累计 {total/G:.1f} GB")
    log(f"move 完成: 移动 {moved} 缺失 {missing} 累计 {total/G:.2f} GB")

elif mode == "delete":
    n = 0; sz = 0; fail = 0; t0 = time.time()
    for root, dirs, fs in os.walk(STG):
        for f in fs:
            p = os.path.join(root, f)
            try:
                s = os.path.getsize(p)
                os.remove(p); n += 1; sz += s
            except Exception as e:
                fail += 1; log(f"DEL FAIL {p}: {e}")
        # 删除空目录
    # 自底向上删空目录
    for root, dirs, fs in os.walk(STG, topdown=False):
        for d in dirs:
            try: os.rmdir(os.path.join(root, d))
            except OSError: pass
    log(f"delete 完成: {n} 个 {sz/G:.2f} GB, 失败 {fail}, 已用 {time.time()-t0:.0f}s")

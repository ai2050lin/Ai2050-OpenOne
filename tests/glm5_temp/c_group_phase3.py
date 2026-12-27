# -*- coding: utf-8 -*-
"""C 组暂存区分轮删除：每轮按字节预算删除，之后调用方核销回收站。
用法: python c_group_phase3.py <budget_GB>
"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STG = os.path.join(HERE, "c_staging")
PROG = os.path.join(HERE, "c_group_phase3_progress.log")
G = 1024 ** 3

budget = float(sys.argv[1]) * G if len(sys.argv) > 1 else 60 * G

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(PROG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")

n = 0; sz = 0; fail = 0; t0 = time.time()
for root, dirs, fs in os.walk(STG):
    for f in sorted(fs):
        if sz >= budget:
            break
        p = os.path.join(root, f)
        try:
            s = os.path.getsize(p)
            os.remove(p); n += 1; sz += s
        except Exception as e:
            fail += 1; log(f"FAIL {p}: {e}")
    if sz >= budget:
        break
log(f"本轮删除 {n} 个 {sz/G:.2f} GB, 失败 {fail}, 已用 {time.time()-t0:.0f}s")

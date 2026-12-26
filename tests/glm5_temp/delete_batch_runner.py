# -*- coding: utf-8 -*-
"""按批删除 T2-B 清单文件（每批 <=44 个，符合 safe-delete 单轮阈值）。
用法: python delete_batch_runner.py <batch_id>"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
batch_file = os.path.join(HERE, 't2b_batches', f'batch_{int(sys.argv[1]):02d}.txt')
files = [l.strip() for l in open(batch_file, encoding='utf-8') if l.strip()]
ok = fail = 0
t0 = time.time()
for p in files:
    try:
        os.remove(p); ok += 1
    except FileNotFoundError:
        ok += 1  # 已被更早轮次删除，视为达成
    except Exception as e:
        fail += 1
        print(f'FAIL {p}: {e}')
print(f'batch_{int(sys.argv[1]):02d}: {ok} 删 / {fail} 败 / 共 {len(files)} / {time.time()-t0:.1f}s')

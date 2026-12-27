# -*- coding: utf-8 -*-
"""C 组批量删除运行器：按清单逐个删除（内部 44/批节奏），带进度日志与失败记录。"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "c_group_delete_list_20261227.txt")
FAIL_LOG = os.path.join(HERE, "c_group_fail_20261227.txt")
PROG_LOG = os.path.join(HERE, "c_group_progress_20261227.log")
CHUNK = 44

# 可选参数：--start N --end M（1-based 闭区间），只处理清单的该行段
start, end = 1, None
args = sys.argv[1:]
if "--start" in args: start = int(args[args.index("--start") + 1])
if "--end" in args: end = int(args[args.index("--end") + 1])

files = [l.strip() for l in open(LIST, encoding="utf-8") if l.strip()]
files = files[start - 1 : end] if end else files[start - 1 :]
total = len(files)
print(f"本段处理第 {start}~{start + total - 1} 行，共 {total} 个文件", flush=True)

t0 = time.time()
done = 0
fails = []
with open(PROG_LOG, "a", encoding="utf-8") as plog:
    plog.write(f"[{time.strftime('%m-%d %H:%M:%S')}] 开始，共 {total} 个\n")
    for i, p in enumerate(files, 1):
        try:
            os.remove(p)
            done += 1
        except FileNotFoundError:
            done += 1  # 已不存在，视为完成
        except Exception as e:
            fails.append(f"{p}\t{e}")
        if i % CHUNK == 0 or i == total:
            el = time.time() - t0
            eta = el / i * (total - i)
            line = f"[{time.strftime('%H:%M:%S')}] 进度 {i}/{total} 成功 {done} 失败 {len(fails)} 已用 {el:.0f}s 预计剩余 {eta:.0f}s"
            plog.write(line + "\n"); plog.flush()
            print(line, flush=True)
            time.sleep(0.2)  # 批间节奏

if fails:
    with open(FAIL_LOG, "w", encoding="utf-8") as fh:
        fh.write("\n".join(fails))
print(f"完成: 成功 {done} / 失败 {len(fails)}", flush=True)
with open(PROG_LOG, "a", encoding="utf-8") as plog:
    plog.write(f"[{time.strftime('%m-%d %H:%M:%S')}] 完成: 成功 {done} 失败 {len(fails)}\n")

# -*- coding: utf-8 -*-
"""C 组清理扫描：gpt5/result 中 12-25 06:00 前的陈旧目录，收集 raw 中间数据文件清单。
只统计与列出，不删除。最终记录（json/csv/log/py/sha256/md/txt 等）一律保留。
"""
import os, datetime, json

BASE = r"D:\AI2050\Ai2050-OpenOne\tests\gpt5\result"
OUT_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c_group_delete_list_20261227.txt")
OUT_SUMMARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c_group_scan_summary_20261227.json")

CUTOFF = datetime.datetime(2026, 12, 25, 6, 0).timestamp()
RAW_EXTS = {".npy", ".npz", ".gz", ".zip"}
EXCLUDE_DIR_NAMES = {"client_visualization_assets"}  # server/research_asset_service.py 引用，硬保护
# 已知硬保护目录（若存在于 result 下）
EXCLUDE_DIR_NAMES_FULL = set()

G = 1024 ** 3
stale_dirs = []
for d in os.listdir(BASE):
    p = os.path.join(BASE, d)
    if not os.path.isdir(p):
        continue
    if d.lower() in EXCLUDE_DIR_NAMES:
        continue
    mt_max = 0
    for root, _, fs in os.walk(p):
        for f in fs:
            try:
                mt_max = max(mt_max, os.stat(os.path.join(root, f)).st_mtime)
            except OSError:
                pass
    if mt_max < CUTOFF:
        stale_dirs.append((d, mt_max))

print(f"陈旧目录数（最后修改 < {datetime.datetime.fromtimestamp(CUTOFF):%m-%d %H:%M}）: {len(stale_dirs)}")

files = []
per_dir = {}
for d, mt in stale_dirs:
    p = os.path.join(BASE, d)
    n = 0; sz = 0
    for root, dirs, fs in os.walk(p):
        # 防御：路径中含排除目录名则跳过
        rel = os.path.relpath(root, BASE)
        if any(part.lower() in EXCLUDE_DIR_NAMES for part in rel.split(os.sep)):
            continue
        for f in fs:
            if os.path.splitext(f)[1].lower() in RAW_EXTS:
                fp = os.path.join(root, f)
                try:
                    s = os.path.getsize(fp)
                except OSError:
                    continue
                files.append(fp)
                n += 1; sz += s
    per_dir[d] = {"raw_files": n, "raw_bytes": sz, "mtime_max": mt}

total = sum(v["raw_bytes"] for v in per_dir.values())
total_n = sum(v["raw_files"] for v in per_dir.values())
print(f"待删 raw 文件: {total_n} 个, {total/G:.2f} GB")

with open(OUT_LIST, "w", encoding="utf-8") as fh:
    fh.write("\n".join(files))

top = sorted(per_dir.items(), key=lambda kv: -kv[1]["raw_bytes"])[:20]
for d, v in top:
    print(f'  {v["raw_bytes"]/G:7.2f} GB  {v["raw_files"]:5d} 个  {d}')

with open(OUT_SUMMARY, "w", encoding="utf-8") as fh:
    json.dump({"cutoff": CUTOFF, "stale_dir_count": len(stale_dirs),
               "total_files": total_n, "total_bytes": total, "per_dir": per_dir}, fh)
print("清单:", OUT_LIST)

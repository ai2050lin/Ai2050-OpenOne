# -*- coding: utf-8 -*-
"""读取 cleanup_inventory JSON，输出按大小排序的汇总表 + 分级清理建议（草案）。"""
import json, os, datetime

BASE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(BASE, 'cleanup_inventory_20261221.json'), encoding='utf-8'))

G = 1024**3
rows = []
for tree, entries in d['trees'].items():
    for e in entries:
        rows.append(e)
rows.sort(key=lambda r: -r['size'])

print(f"{'大小':>10} {'原始场':>9} {'打包':>7} {'正式':>7} {'回执':>4} {'最后修改':>11}  目录")
for r in rows:
    if r['size'] < 100 * 1024**2:
        continue
    mt = r.get('mtime_max')
    mts = datetime.datetime.fromtimestamp(mt).strftime('%m-%d') if mt else '?'
    print(f"{r['size']/G:10.2f} {r.get('raw',0)/G:9.2f} {r.get('pkg',0)/G:7.2f} {r.get('formal',0)/G:7.2f} {r.get('receipts',0):4d} {mts:>11}  {r['parent']}/{r['name']}")

tot = sum(r['size'] for r in rows)
raw_tot = sum(r.get('raw', 0) for r in rows)
pkg_tot = sum(r.get('pkg', 0) for r in rows)
formal_tot = sum(r.get('formal', 0) for r in rows)
print(f"\n合计: {tot/G:.1f} GB | 原始场(npy/npz/pt等): {raw_tot/G:.1f} | 打包(gz/zip): {pkg_tot/G:.1f} | 正式记录(json/md等): {formal_tot/G:.1f}")

# 大目录的子目录细分（>3GB 的前几名）
print('\n=== 超过 3GB 目录的子目录细分 ===')
for r in rows:
    if r['size'] > 3 * G and r.get('children'):
        print(f"\n[{r['parent']}/{r['name']}]")
        for c in sorted(r['children'], key=lambda x: -x['size'])[:8]:
            if c['size'] > 200 * 1024**2:
                mt = c.get('mtime_max')
                mts = datetime.datetime.fromtimestamp(mt).strftime('%m-%d') if mt else '?'
                print(f"   {c['size']/G:8.2f} GB  raw={c.get('raw',0)/G:6.2f} rcpt={c.get('receipts',0):3d} {mts}  {c['name']}")

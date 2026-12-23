# -*- coding: utf-8 -*-
"""tests/{gpt5,glm5}/result 全量盘点：按顶层子目录聚合大小、时间、文件类型、回执标记。
输出 JSON + 控制台进度。只读，不改任何文件。"""
import os, sys, json, time

BASE = os.path.dirname(os.path.abspath(__file__))
ROOTS = [
    os.path.join(BASE, '..', 'gpt5', 'result'),
    os.path.join(BASE, '..', 'glm5', 'result'),
    os.path.join(BASE, '..', 'result'),
]
RAW_EXT = {'.npy', '.npz', '.pt', '.pth', '.u16', '.bin', '.safetensors', '.dat'}
PKG_EXT = {'.gz', '.zip', '.tar'}
FORMAL_EXT = {'.json', '.jsonl', '.md', '.html', '.csv', '.pdf', '.txt', '.xlsx', '.sqlite3'}
RECEIPT_NAMES = {'review.json', 'archive-files.json', 'artifacts.json'}

def scan_tree(path):
    """遍历目录，返回聚合统计。"""
    st = {'size': 0, 'files': 0, 'raw': 0, 'pkg': 0, 'formal': 0, 'other': 0,
          'receipts': 0, 'mtime_min': None, 'mtime_max': None, 'ext': {}}
    if not os.path.isdir(path):
        return st
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            s = e.stat(follow_symlinks=False)
                            sz = s.st_size
                            mt = s.st_mtime
                            ext = os.path.splitext(e.name)[1].lower()
                            st['size'] += sz
                            st['files'] += 1
                            if ext in RAW_EXT:
                                st['raw'] += sz
                            elif ext in PKG_EXT:
                                st['pkg'] += sz
                            elif ext in FORMAL_EXT:
                                st['formal'] += sz
                            else:
                                st['other'] += sz
                            st['ext'][ext or '(noext)'] = st['ext'].get(ext or '(noext)', 0) + sz
                            if e.name in RECEIPT_NAMES or e.name.endswith('.sha256') or 'receipt' in e.name.lower():
                                st['receipts'] += 1
                            if st['mtime_min'] is None or mt < st['mtime_min']:
                                st['mtime_min'] = mt
                            if st['mtime_max'] is None or mt > st['mtime_max']:
                                st['mtime_max'] = mt
                    except OSError:
                        pass
        except OSError:
            pass
    return st

def top_ext(ext_d, n=4):
    return ', '.join(f'{k}:{v/1073741824:.1f}G' for k, v in
                     sorted(ext_d.items(), key=lambda x: -x[1])[:n] if v > 1024**2)

report = {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'trees': {}}
for root in ROOTS:
    tname = os.path.normpath(root).split(os.sep)[-3] if 'result' in os.path.normpath(root).split(os.sep)[-1] else None
    if not os.path.isdir(root):
        continue
    label = root.replace('\\', '/').split('/tests/')[-1]
    print(f'== 扫描 {label} ==', flush=True)
    entries = []
    try:
        children = sorted(os.listdir(root))
    except OSError:
        children = []
    total = len(children)
    for i, name in enumerate(children, 1):
        p = os.path.join(root, name)
        if os.path.isdir(p):
            st = scan_tree(p)
        else:
            try:
                s = os.stat(p)
                st = {'size': s.st_size, 'files': 1, 'raw': 0, 'pkg': 0, 'formal': 0,
                      'other': s.st_size, 'receipts': 0,
                      'mtime_min': s.st_mtime, 'mtime_max': s.st_mtime,
                      'ext': {os.path.splitext(name)[1].lower(): s.st_size}}
            except OSError:
                continue
        st.pop('ext', None) if False else None
        rec = {'name': name, 'parent': label}
        rec.update({k: (round(v, 1) if isinstance(v, float) else v) for k, v in st.items() if k != 'ext'})
        rec['ext_top'] = top_ext(st['ext'])
        entries.append(rec)
        if st['size'] > 3 * 1024**3:
            kids = []
            try:
                for kn in sorted(os.listdir(p)):
                    kp = os.path.join(p, kn)
                    if os.path.isdir(kp):
                        kst = scan_tree(kp)
                        kr = {'name': f'{name}/{kn}'}
                        kr.update({k: (round(v, 1) if isinstance(v, float) else v) for k, v in kst.items() if k != 'ext'})
                        kids.append(kr)
            except OSError:
                pass
            rec['children'] = kids
        print(f'  [{i}/{total}] {name}: {st["size"]/1073741824:.2f} GB, {st["files"]} files', flush=True)
    report['trees'][label] = entries

out = os.path.join(BASE, 'cleanup_inventory_20261221.json')
with open(out, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=1)
print(f'清单已保存: {out}', flush=True)

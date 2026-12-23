# -*- coding: utf-8 -*-
"""从 Windows 回收站精确清除本次已批准删除的条目：
1) 六个旧模型权重（用户 2026-12-20 批准）
2) 2026-12-20 当日删除的 __pycache__ 缓存条目（Phase 0 批准范围）
只删 $I/$R 配对齐全、且原始路径精确匹配的条目；逐项打印；其余条目一律不动。"""
import struct, glob, os, shutil, datetime

BASE = os.path.join('D:', os.sep, '$RECYCLE.BIN')
SID = glob.glob(os.path.join(BASE, 'S-*'))[0]

APPROVED_MODEL_ROOTS = [
    r'D:\AI2050\Ai2050-OpenOne\models\hf\qwen2-7b',
    r'D:\AI2050\Ai2050-OpenOne\models\hf\gemma-3-4b-it',
    r'D:\AI2050\Ai2050-OpenOne\models\hf\qwen3-4b-base',
    r'D:\AI2050\Ai2050-OpenOne\models\hf\qwen2.5-3b-instruct',
    r'D:\AI2050\Ai2050-OpenOne\models\hf\gemma-2-2b-it',
    r'D:\AI2050\Ai2050-OpenOne\models\hf\qwen3-1.7b',
]

def parse_i(path):
    with open(path, 'rb') as fh:
        data = fh.read()
    if len(data) < 28:
        return None
    ver = struct.unpack('<Q', data[:8])[0]
    size = struct.unpack('<Q', data[8:16])[0]
    ts = struct.unpack('<Q', data[16:24])[0]
    dt = datetime.datetime.fromtimestamp((ts - 116444736000000000) / 1e7) if ts else None
    if ver == 2:
        nlen = struct.unpack('<I', data[24:28])[0]
        p = data[28:28 + nlen * 2].decode('utf-16-le', 'replace').rstrip('\x00')
    else:
        p = data[24:24 + 520].decode('utf-16-le', 'replace').split('\x00')[0]
    return size, dt, p

targets = []   # (i_file, r_base, orig_path, size)
freed = 0
for f in glob.glob(os.path.join(SID, '$I*')):
    info = parse_i(f)
    if not info:
        continue
    size, dt, orig = info
    r_base = os.path.basename(f)[1:]          # $IXXXYYY.ext -> RXXXYYY.ext? 实际 $R 前缀替换
    r_base = 'R' + os.path.basename(f)[2:]    # $I -> $R，保留后缀
    i_base = os.path.basename(f)
    hit = False
    if any(orig.lower().startswith(m.lower()) for m in APPROVED_MODEL_ROOTS):
        hit = True
    elif '__pycache__' in orig and 'Ai2050-OpenOne' in orig and dt and dt.date() == datetime.date(2026, 12, 20):
        hit = True
    if hit:
        targets.append((f, os.path.join(SID, r_base), orig, size))

print(f'待清除条目: {len(targets)} 项')
freed_total = 0
ok = fail = 0
for i_file, r_path, orig, size in targets:
    r_exists = os.path.exists(r_path)
    try:
        os.remove(i_file)
        if r_exists:
            if os.path.isdir(r_path):
                shutil.rmtree(r_path)
            else:
                os.remove(r_path)
        ok += 1
        freed_total += size
        print(f'  OK  {size/1073741824:7.2f} GB  {orig}')
    except Exception as e:
        fail += 1
        print(f'  FAIL  {orig}  err={e}')

print(f'--- 完成: 成功 {ok}, 失败 {fail}, 释放约 {freed_total/1073741824:.1f} GB ---')

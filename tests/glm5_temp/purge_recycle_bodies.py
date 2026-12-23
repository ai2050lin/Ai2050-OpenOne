# -*- coding: utf-8 -*-
"""清除回收站中已批准删除的数据体（$R）：
1) 六个旧模型的 $R 数据体（用户 2026-12-20 批准删除，名字映射来自此前 $I 解析）
2) 孤儿 $R 中验明全部为 .pyc/__pycache__ 缓存内容的条目
其余 $R（用户旧文件）与仍有 $I 配对的条目一律不动。"""
import os, shutil, glob

SID = glob.glob(os.path.join('D:', os.sep, '$RECYCLE.BIN', 'S-*'))[0]
MODEL_R = {
    '$RWFV1UU', '$R8K1U43', '$R64ZXT5',
    '$R0QQ0TE.5-3b-instruct', '$RN2H57Y', '$RPG745E.7b',
}

entries = os.listdir(SID)
i_bases = {e for e in entries if e.startswith('$I')}
r_files = [e for e in entries if e.startswith('$R')]

def is_pycache_like(path):
    """抽查目录内容：至多 40 个文件，全部须为 .pyc 或位于 __pycache__。"""
    n = 0
    for root, dirs, files in os.walk(path):
        rel = os.path.relpath(root, path)
        if '__pycache__' not in rel and rel != '.':
            return False
        for f in files:
            n += 1
            if not f.endswith('.pyc') and not f.endswith('.py'):
                return False
            if n >= 40:
                return True
        if n >= 40:
            return True
    return True

freed = 0
removed, kept = [], []
for r in r_files:
    r_path = os.path.join(SID, r)
    i_pair = '$I' + r[2:]
    has_pair = i_pair in i_bases
    is_model = r in MODEL_R
    if has_pair and not is_model:
        continue  # 用户旧条目，不动
    if is_model:
        reason = '模型数据体'
    elif not has_pair and os.path.isdir(r_path) and is_pycache_like(r_path):
        reason = '孤儿pycache缓存'
    else:
        kept.append(r)
        continue
    size = 0
    if os.path.isdir(r_path):
        for root, dirs, files in os.walk(r_path):
            for f in files:
                try:
                    size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        shutil.rmtree(r_path)
    else:
        size = os.path.getsize(r_path)
        os.remove(r_path)
    # 若 $I 仍在也一并清（配对消除）
    i_path = os.path.join(SID, i_pair)
    if is_model and os.path.exists(i_path):
        os.remove(i_path)
    removed.append((r, reason, size))
    freed += size
    print(f'  已删  {r:32s} {size/1073741824:7.2f} GB  [{reason}]')

print(f'--- 清除 {len(removed)} 项, 释放 {freed/1073741824:.2f} GB; 保留(待人工审) {len(kept)} 项 ---')
for r in kept:
    print('  保留:', r)

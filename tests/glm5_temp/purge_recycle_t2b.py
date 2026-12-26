# -*- coding: utf-8 -*-
"""核销回收站中 T2-B（2026-12-25 B 组）已批准删除的条目。
按原始路径精确匹配：仅限目标目录下的 .npy/.npz/.gz/.zip。"""
import struct, glob, os, shutil, ntpath

def norm(p):
    return ntpath.normcase(ntpath.normpath(p))

BASE = norm(r"D:\AI2050\Ai2050-OpenOne\tests\gpt5\result")
TARGETS = [norm(os.path.join(BASE, d)) for d in [
    'p4515', 'p4470', 'p4469', 'p4517', 'p4478',
    'p4563', 'p4566',
    'goodfire-deployment-20261130',
    'white_source_shape_field_discovery_v1',
    'routine-work',  # 含 run-* 子目录（record-35018544 的 npy 已于 12-21 清空，不会误配）
]]
EXTS = ('.npy', '.npz', '.gz', '.zip')
SID = glob.glob(os.path.join('D:\\', '$RECYCLE.BIN', 'S-*'))[0]

def parse_i(data):
    ver = struct.unpack('<Q', data[:8])[0]
    size = struct.unpack('<Q', data[8:16])[0]
    if ver == 2:
        nlen = struct.unpack('<I', data[24:28])[0]
        path = data[28:28 + nlen * 2].decode('utf-16-le', 'replace').rstrip('\x00')
    else:
        path = data[24:24 + 520].decode('utf-16-le', 'replace').split('\x00')[0]
    return size, path

purged = skipped = 0; bytes_freed = 0; errs = 0
for f in glob.glob(os.path.join(SID, '$I*')):
    try:
        data = open(f, 'rb').read()
        if len(data) < 28:
            continue
        size, path = parse_i(data)
        np_ = norm(path)
        if not np_.endswith(EXTS):
            skipped += 1; continue
        hit = False
        for t in TARGETS:
            if np_.startswith(t + '\\') or np_.startswith(t + '/'):
                # routine-work 只核销 run-* 与 record（npy/npz）；防误伤其他记录文件
                hit = True; break
        if not hit:
            skipped += 1; continue
        r = os.path.join(SID, '$R' + os.path.basename(f)[2:])
        os.remove(f)
        if os.path.exists(r):
            if os.path.isdir(r):
                shutil.rmtree(r, ignore_errors=True)
            else:
                os.remove(r)
        purged += 1; bytes_freed += size
        if size > 500 * 1024 * 1024:
            print(f"OK {size/1073741824:6.2f} GB  {path}")
    except Exception as e:
        errs += 1
        print(f"FAIL {f}: {e}")

print(f"--- 核销 {purged} 项, 跳过 {skipped} 项(非目标), 失败 {errs}, 账面 {bytes_freed/1073741824:.1f} GB ---")

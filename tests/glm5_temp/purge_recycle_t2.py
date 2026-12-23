# -*- coding: utf-8 -*-
"""核销回收站中 T2 已批准删除的条目（按原始路径精确匹配，仅 npy/npz）。"""
import struct, glob, os, shutil, ntpath

def norm(p):
    return ntpath.normcase(ntpath.normpath(p))

TARGETS = [
    norm(r"D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine-work\record-35018544-7b1b-4897-a434-906dbea9636c"),
    norm(r"D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2"),
    norm(r"D:\AI2050\Ai2050-OpenOne\tests\glm5\result\qwen14_client_v2"),
    norm(r"D:\AI2050\Ai2050-OpenOne\tests\glm5\result\qwen14_mlp_b28_b39_v2"),
]
EXTS = ('.npy', '.npz')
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

purged = skipped = 0; bytes_freed = 0
for f in glob.glob(os.path.join(SID, '$I*')):
    try:
        data = open(f, 'rb').read()
        if len(data) < 28:
            continue
        size, path = parse_i(data)
        np_ = norm(path)
        if not np_.endswith(EXTS):
            skipped += 1
            continue
        if not any(np_.startswith(t + os.sep) or np_.startswith(t + '\\') for t in TARGETS):
            skipped += 1
            continue
        r = os.path.join(SID, '$R' + os.path.basename(f)[2:])
        os.remove(f)
        if os.path.exists(r):
            if os.path.isdir(r):
                shutil.rmtree(r, ignore_errors=True)
            else:
                os.remove(r)
        purged += 1
        bytes_freed += size
        print(f"OK {size/1048576:8.1f} MB  {path}")
    except Exception as e:
        print(f"FAIL {f}: {e}")

print(f"--- 核销 {purged} 项, 跳过 {skipped} 项(非目标), 账面 {bytes_freed/1073741824:.1f} GB ---")

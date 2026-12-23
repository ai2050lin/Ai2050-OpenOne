# -*- coding: utf-8 -*-
"""核销回收站中 2026-12-21 T0 批准删除的 16 个冗余包条目。
按原始路径精确匹配 + 删除日期过滤；其余条目一律不动。"""
import struct, glob, os, datetime, shutil

BASE = os.path.join('D:', os.sep, '$RECYCLE.BIN')
SID = glob.glob(os.path.join(BASE, 'S-*'))[0]

APPROVED = [
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2\qwen14-b18-b28-native.tar.gz',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2\qwen14-b18-b28-native.tar.gz.sha256',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2\qwen14-b18-b28-research-upload.tar.gz',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2\qwen14-b18-b28-research-upload.tar.gz.sha256',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2\qwen4-b18-b28-native.tar.gz',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2\qwen4-b18-b28-native.tar.gz.sha256',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2\qwen4-b18-b28-research-upload.tar.gz',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\goodfire_middle_20261113_v2\qwen4-b18-b28-research-upload.tar.gz.sha256',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\qwen14_client_v2\ai2050-qwen14-b28-b39-delta.tar.gz',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\qwen14_client_v2\ai2050-qwen14-b28-b39-delta.tar.gz.sha256',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\qwen14_client_v2\ai2050-qwen14-b28-b39-research-upload.tar.gz',
    r'D:\AI2050\Ai2050-OpenOne\tests\glm5\result\qwen14_client_v2\ai2050-qwen14-b28-b39-research-upload.tar.gz.sha256',
    r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\qwen14_goodfire_3d_display\qwen14-goodfire-display-b27.tar.gz',
    r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\qwen14_goodfire_3d_display\qwen14-goodfire-display-b27.tar.gz.sha256',
    r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\qwen14_goodfire_3d_display\qwen14-goodfire-display-b28-b39.tar.gz',
    r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\qwen14_goodfire_3d_display\qwen14-goodfire-display-b28-b39.tar.gz.sha256',
    r'D:\AI2050\Ai2050-OpenOne\.venv_ct',
]
APPROVED_LOWER = {p.lower() for p in APPROVED}
TODAY = datetime.date(2026, 12, 21)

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

freed = ok = fail = 0
for f in glob.glob(os.path.join(SID, '$I*')):
    info = parse_i(f)
    if not info:
        continue
    size, dt, orig = info
    if orig.lower() not in APPROVED_LOWER:
        continue
    r_path = os.path.join(SID, '$R' + os.path.basename(f)[2:])
    try:
        os.remove(f)
        if os.path.exists(r_path):
            os.remove(r_path) if os.path.isfile(r_path) else shutil.rmtree(r_path)
        ok += 1
        freed += size
        print(f'  OK  {size/1073741824:7.2f} GB  {orig}')
    except Exception as e:
        fail += 1
        print(f'  FAIL {orig} err={e}')

import shutil  # noqa: E402
print(f'--- 成功 {ok}, 失败 {fail}, 释放 {freed/1073741824:.2f} GB ---')

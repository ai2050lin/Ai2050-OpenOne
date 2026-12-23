# -*- coding: utf-8 -*-
"""解析 Windows 回收站 $I 元数据，列出原始路径、大小、删除时间。只读。"""
import struct, glob, os, datetime

base = os.path.join('D:', os.sep, '$RECYCLE.BIN')
sids = glob.glob(os.path.join(base, 'S-*'))
print('SID dirs:', sids)
total = 0
rows = []
for sid in sids:
    for f in sorted(glob.glob(os.path.join(sid, '$I*'))):
        try:
            with open(f, 'rb') as fh:
                data = fh.read()
            if len(data) < 28:
                continue
            ver = struct.unpack('<Q', data[:8])[0]
            size = struct.unpack('<Q', data[8:16])[0]
            ts = struct.unpack('<Q', data[16:24])[0]
            dt = datetime.datetime.fromtimestamp((ts - 116444736000000000) / 1e7) if ts else None
            if ver == 2 and len(data) >= 28:
                nlen = struct.unpack('<I', data[24:28])[0]
                path = data[28:28 + nlen * 2].decode('utf-16-le', 'replace').rstrip('\x00')
            else:
                path = data[24:24 + 520].decode('utf-16-le', 'replace').split('\x00')[0]
            total += size
            rows.append((size, dt, path, os.path.basename(f)))
        except Exception as e:
            print('ERR', f, e)
rows.sort(reverse=True)
for size, dt, path, name in rows:
    d = dt.strftime('%m-%d %H:%M') if dt else '?'
    print(f'{size/1073741824:8.2f} GB  {d}  {path}   [{name}]')
print(f'--- 共 {len(rows)} 项, 合计 {total/1073741824:.1f} GB ---')

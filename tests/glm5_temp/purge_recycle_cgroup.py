# -*- coding: utf-8 -*-
"""核销回收站中 C 组已批准条目：按原始路径精确配对（清单匹配），逐项删除 $I/$R。"""
import os, struct, glob, shutil, time, ntpath

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "c_group_delete_list_20261227.txt")
PROG = os.path.join(HERE, "c_group_purge_progress.log")

def norm(p):
    return ntpath.normcase(ntpath.normpath(p))

approved = set()
for l in open(LIST, encoding="utf-8"):
    l = l.strip()
    if l:
        approved.add(norm(l))
print(f"批准清单: {len(approved)} 条", flush=True)

SID = glob.glob(os.path.join("D:\\", "$RECYCLE.BIN", "S-*"))[0]
meta_files = glob.glob(os.path.join(SID, "$I*"))
print(f"回收站 $I 元数据: {len(meta_files)} 条", flush=True)

t0 = time.time()
ok = fail = skip = 0
freed = 0
for i, f in enumerate(sorted(meta_files), 1):
    try:
        data = open(f, "rb").read()
        if len(data) < 28:
            skip += 1; continue
        ver = struct.unpack("<Q", data[:8])[0]
        size = struct.unpack("<Q", data[8:16])[0]
        if ver == 2:
            nlen = struct.unpack("<I", data[24:28])[0]
            orig = data[28:28 + nlen * 2].decode("utf-16-le", "replace").rstrip("\x00")
        else:
            orig = data[24:24 + 520].decode("utf-16-le", "replace").split("\x00")[0]
        if norm(orig) not in approved:
            skip += 1; continue
        r = os.path.join(SID, "$R" + os.path.basename(f)[2:])
        if os.path.isfile(r):
            os.remove(r)
        elif os.path.isdir(r):
            shutil.rmtree(r, ignore_errors=True)
        os.remove(f)
        ok += 1; freed += size
    except Exception as e:
        fail += 1
        print(f"FAIL {f}: {e}", flush=True)
    if i % 200 == 0:
        el = time.time() - t0
        print(f"进度 {i}/{len(meta_files)} 核销 {ok} 跳过 {skip} 失败 {fail} 已释放 {freed/1073741824:.1f} GB 已用 {el:.0f}s", flush=True)
        with open(PROG, "a", encoding="utf-8") as fh:
            fh.write(f"[{time.strftime('%H:%M:%S')}] {i}/{len(meta_files)} ok={ok} skip={skip} fail={fail} freed={freed/1073741824:.1f}GB\n")

print(f"核销完成: 匹配删除 {ok} 项, 非目标跳过 {skip}, 失败 {fail}, 释放 {freed/1073741824:.1f} GB", flush=True)

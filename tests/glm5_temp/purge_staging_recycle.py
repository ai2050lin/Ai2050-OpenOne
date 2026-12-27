# -*- coding: utf-8 -*-
"""核销回收站中暂存区（c_staging）条目：按原始路径前缀匹配。"""
import os, struct, glob, shutil, time, ntpath

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "c_group_phase3_progress.log")
PREFIX = ntpath.normcase(ntpath.normpath(r"D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\c_staging"))
G = 1024 ** 3

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(PROG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")

SID = glob.glob(os.path.join("D:\\", "$RECYCLE.BIN", "S-*"))[0]
meta_files = glob.glob(os.path.join(SID, "$I*"))
t0 = time.time(); ok = fail = skip = 0; freed = 0
for f in meta_files:
    try:
        data = open(f, "rb").read()
        if len(data) < 28:
            continue
        ver = struct.unpack("<Q", data[:8])[0]
        size = struct.unpack("<Q", data[8:16])[0]
        if ver == 2:
            nlen = struct.unpack("<I", data[24:28])[0]
            orig = data[28:28 + nlen * 2].decode("utf-16-le", "replace").rstrip("\x00")
        else:
            orig = data[24:24 + 520].decode("utf-16-le", "replace").split("\x00")[0]
        if not ntpath.normcase(ntpath.normpath(orig)).startswith(PREFIX):
            skip += 1; continue
        r = os.path.join(SID, "$R" + os.path.basename(f)[2:])
        if os.path.isfile(r):
            os.remove(r)
        elif os.path.isdir(r):
            shutil.rmtree(r, ignore_errors=True)
        os.remove(f)
        ok += 1; freed += size
    except Exception as e:
        fail += 1; log(f"FAIL {f}: {e}")
log(f"核销完成: 删除 {ok} 项, 跳过 {skip}, 失败 {fail}, 释放 {freed/G:.1f} GB, 已用 {time.time()-t0:.0f}s")

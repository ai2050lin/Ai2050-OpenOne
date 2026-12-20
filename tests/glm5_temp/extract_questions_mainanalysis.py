# -*- coding: utf-8 -*-
"""从 research/MainAnalysis/*.md 中提取 提问： 到 回答： 之间的内容，
汇总为「md文件名称 + 提问」格式的新文件。"""
import os, re, io

BASE = r"D:\AI2050\Ai2050-OpenOne\research\MainAnalysis"
OUT = os.path.join(BASE, "提问汇总.md")

entries = []
no_q_files = []
for fn in sorted(os.listdir(BASE)):
    if not fn.lower().endswith(".md") or fn == "提问汇总.md":
        continue
    path = os.path.join(BASE, fn)
    with io.open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    # 按 "提问：" 切块，取到下一个 "回答：" 为止（支持多提问块）
    blocks = re.split(r"提问：", text)[1:]
    if not blocks:
        no_q_files.append(fn)
        continue
    for i, blk in enumerate(blocks, 1):
        seg = blk.split("回答：")[0]
        # 清理首尾空行，保留内部换行与缩进
        lines = [ln.rstrip() for ln in seg.splitlines()]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        content = "\n".join(lines).strip()
        if not content:
            continue
        title = os.path.splitext(fn)[0]
        suffix = f"（提问{i}）" if len(blocks) > 1 else ""
        entries.append(f"## {title}{suffix}\n\n{content}\n")

with io.open(OUT, "w", encoding="utf-8") as f:
    f.write("# MainAnalysis 提问汇总\n\n")
    f.write(f"共提取 {len(entries)} 条提问，来自 {len(entries) and ''}"
            f"{len(set(e.split(chr(10))[0] for e in entries))} 个文件。\n\n---\n\n")
    f.write("\n---\n\n".join(entries))

print(f"提取 {len(entries)} 条提问 -> {OUT}")
if no_q_files:
    print(f"无『提问：』标记的文件 {len(no_q_files)} 个:")
    for fn in no_q_files:
        print("  ", fn)

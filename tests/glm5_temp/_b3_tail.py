import os
from pathlib import Path

NL = chr(10)
day = Path(r'D:\AI2050\Ai2050-OpenOne\.workbuddy\memory\2026-12-04.md')
line = ('- 清理（%s）：删除本轮排练目录 `tests/glm5_temp/unaided_colour_coefficient_confirm_rehearsal/` 与 `_b2_*.txt`、`_b3_*.txt`/`_b3_memo_body.md` 临时文件（进回收站，未释放空间）；保留 `_b3_memo.py`（MEMO 登记包装）、`_b3_mem.py`、`_b3_tail_a/b.py`、`_b3_asm.py`、`_b3_arms.py`、`_b3_read.py`、`_b3_npz.py` 与 `_b2_*.py`/json（事后描述脚本）。正式脚本 sha256 `09449673…` 与归档一致，结果目录 15 文件 79.5 MB 完整。工作目录 `result/routine-work/run-ib6yequn`（21 文件 117 MB，含 scan-partial.npz 37 MB 与仅存于本地的 reproducibility.json、server-receipt.json）未动，待人工确认后删。' % __import__('datetime').datetime.now().strftime('%H:%M'))
txt = day.read_bytes().decode('utf-8')
if '清理（' not in txt:
    with open(day, 'a', encoding='utf-8', newline='') as f:
        f.write(line + NL)
print('done')

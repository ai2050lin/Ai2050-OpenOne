# -*- coding: utf-8 -*-
"""临时验证：编号锁在两个进程之间互斥，且释放后不依赖删除文件。"""
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('memo_phase_tool', ROOT / 'tools/memo_phase.py')
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
out = []
if len(sys.argv) > 1 and sys.argv[1] == 'hold':
    with tool.Lock():
        time.sleep(1.5)
    sys.exit(0)
child = subprocess.Popen([sys.executable, '-B', __file__, 'hold'])
time.sleep(0.6)                      # 确保子进程已经拿到锁
t0 = time.monotonic()
blocked = False
with tool.Lock():
    waited = time.monotonic() - t0
    blocked = waited > 0.5
child.wait()
with tool.Lock():                    # 子进程退出后可以立刻再次拿到，不需要删任何文件
    again = time.monotonic() - t0 - waited
out.append('子进程持锁期间本进程等待 %.2f 秒（互斥=%s）' % (waited, blocked))
out.append('锁文件存在=%s，大小=%d 字节' % (tool.LOCK.exists(), tool.LOCK.stat().st_size if tool.LOCK.exists() else -1))
out.append('RESULT %s' % ('OK' if blocked and child.returncode == 0 else 'FAIL'))
(ROOT / 'tests/glm5_temp/_lock_test.txt').write_text('\n'.join(out), encoding='utf-8', newline='')

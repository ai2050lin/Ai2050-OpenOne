# 临时诊断：W5 selftest independent 场景域内锚细节
import sys, json
import numpy as np
sys.path.insert(0, 'tests/gpt5')
import importlib.util
spec = importlib.util.spec_from_file_location('w5', 'tests/gpt5/unaided_attr_w5_crossdomain.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

# 复刻 selftest 的 run('independent')，但打印 conclusion
# 最简单：monkeypatch selftest 内部不可行，直接抄 run 逻辑太长。
# 改法：调用 selftest 前先 patch analyse 返回值记录。
orig_analyse = m.analyse
kept = []
def spy(folder, spec2, rows):
    c = orig_analyse(folder, spec2, rows)
    kept.append((folder.name, c))
    return c
m.analyse = spy
try:
    m.selftest()
except AssertionError as e:
    pass
for name, c in kept:
    print('===', name, c['verdict'] if isinstance(c['verdict'], str) else json.dumps(c['verdict'], ensure_ascii=False)[:200])
    print(json.dumps(c['intra'], ensure_ascii=False)[:2000])

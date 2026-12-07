import json, re, subprocess, sys
from pathlib import Path

ROOT = Path(r'D:\AI2050\Ai2050-OpenOne')
PY = str(ROOT / '.venv' / 'Scripts' / 'python.exe')
TOOL = str(ROOT / 'tools' / 'memo_phase.py')
BODY = ROOT / 'tests' / 'glm5_temp' / '_b3_memo_body.md'
OUT = ROOT / 'tests' / 'glm5_temp' / '_b3_memo.txt'
TITLE = '颜色线B3单层系数确认：TECH-FAIL（正对照·供体），量具零方差与符号缺陷'
log = []


def run(*a):
    r = subprocess.run([PY, '-B', '-X', 'utf8', TOOL, *a], capture_output=True, text=True, encoding='utf-8', errors='replace', cwd=str(ROOT))
    log.append('$ ' + ' '.join(a) + NL + (r.stdout or '') + (r.stderr or '') + NL + 'EXIT=' + str(r.returncode) + NL)
    return r


NL = chr(10)
text = BODY.read_text(encoding='utf-8')
assert '## Phase' not in text, 'body must not carry a level-2 phase heading'
if '--append' in sys.argv:
    phase = int(sys.argv[sys.argv.index('--append') + 1])
    r = run('append', '--phase', str(phase), '--body', str(BODY), '--target', 'gpt5')
    r = run('check')
else:
    r = run('next', '--title', TITLE, '--target', 'gpt5')
OUT.write_text(NL.join(log), encoding='utf-8')
print('done')

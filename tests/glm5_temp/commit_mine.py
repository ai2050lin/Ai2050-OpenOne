# -*- coding: utf-8 -*-
"""本地提交：只提交本线的文件。AGENTS.md 只取第 15 条，另一条线未完成的第 14 条留在工作区。"""
import difflib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests/glm5_temp/_commit_report.txt'
MINE = ['.gitignore', 'AGENTS.md', 'data/rules/LEDGER.md', 'data/rules/ledger.json',
        'research/glm5/docs/AGI_GLM5_MEMO.md', 'research/glm5/docs/AGI_GPT5_MEMO.md',
        'research/gpt5/docs/AGI_GPT5_MEMO.md', 'tests/glm5/test_archive_backlog.py',
        'tests/glm5/test_memo_phase.py', 'tests/glm5/verify_status_panel_independent.py',
        'tools/archive_backlog.py', 'tools/memo_phase.py', 'tools/rules_ingest_q14_20261130.py']
log = []


def git(*args, data=None):
    return subprocess.run(['git', '-c', 'core.quotepath=false', *args], cwd=ROOT, input=data,
                          capture_output=True)


committed = False
try:
    if git('diff', '--cached', '--name-only').stdout.strip():
        raise SystemExit('暂存区不为空，有人正在提交，本次不动')
    ledger = json.loads((ROOT / 'data/rules/ledger.json').read_text(encoding='utf-8'))
    if len(ledger['rules']) != 133 or ledger.get('version') != 5:
        raise SystemExit('规则账本不是预期的 133 条 / version 5')
    # ---- AGENTS.md：只把第 15 条送进暂存区 ----
    head = git('show', 'HEAD:AGENTS.md').stdout.decode('utf-8').split('\n')
    work = [l.rstrip('\r') for l in (ROOT / 'AGENTS.md').read_bytes().decode('utf-8').split('\n')]
    mine = [l for l in work if l.startswith('15. **研究记录编号只有一个入口。**')]
    if len(mine) != 1:
        raise SystemExit('AGENTS.md 里找不到唯一的第 15 条')
    k = next(i for i, l in enumerate(head) if l.startswith('## 1. '))
    new = head[:k] + [mine[0], ''] + head[k:]
    patch = ''.join(difflib.unified_diff([l + '\n' for l in head], [l + '\n' for l in new],
                                         fromfile='a/AGENTS.md', tofile='b/AGENTS.md'))
    done = git('apply', '--cached', '--whitespace=nowarn', '-', data=patch.encode('utf-8'))
    if done.returncode:
        raise SystemExit('AGENTS.md 部分暂存失败：%s' % done.stderr.decode('utf-8', 'replace')[:300])
    staged_agents = git('diff', '--cached', '--', 'AGENTS.md').stdout.decode('utf-8')
    added = [l for l in staged_agents.splitlines() if l.startswith('+') and not l.startswith('+++')]
    if len(added) != 2 or '14. **' in staged_agents:
        raise SystemExit('AGENTS.md 暂存内容不符合预期：%r' % added)
    # ---- 其余文件整文件加入 ----
    done = git('add', '--', *[p for p in MINE if p != 'AGENTS.md'])
    if done.returncode:
        raise SystemExit('git add 失败：%s' % done.stderr.decode('utf-8', 'replace')[:300])
    staged = sorted(git('diff', '--cached', '--name-only').stdout.decode('utf-8').split())
    if staged != sorted(MINE):
        raise SystemExit('暂存清单与预期不一致，不提交：%r' % staged)
    log.append(git('diff', '--cached', '--stat').stdout.decode('utf-8', 'replace'))
    message = ROOT / 'tests/glm5_temp/_commit_msg.txt'
    done = git('commit', '-F', str(message))
    committed = done.returncode == 0
    log.append('commit exit=%d' % done.returncode)
    log.append(done.stdout.decode('utf-8', 'replace'))
    log.append(done.stderr.decode('utf-8', 'replace')[-600:])
    log.append(git('log', '-1', '--format=%H %ad %s', '--date=format:%Y-%m-%d %H:%M').stdout.decode('utf-8', 'replace'))
    log.append('--- 提交后仍在工作区的 AGENTS.md 差异（应只剩另一条线的第 14 条） ---')
    log.append(git('diff', '--stat', '--', 'AGENTS.md').stdout.decode('utf-8', 'replace'))
except SystemExit as exc:
    log.append('ABORT %s' % exc)
    if not committed:
        git('restore', '--staged', '--', *MINE)   # 没提交就把暂存撤回，工作区文件不动
        log.append('已撤回暂存；工作区文件未动')
OUT.write_text('\n'.join(log), encoding='utf-8', newline='')
print('exit', 0 if not any(l.startswith('ABORT') for l in log) else 1)

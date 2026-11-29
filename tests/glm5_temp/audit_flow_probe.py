"""Read-only audit probe: how many G-line result dirs exist, how many went through the archive runner."""
import os, json, time, re
from pathlib import Path

ROOT = Path('D:/AI2050/Ai2050-OpenOne')
OUT = Path('D:/AI2050/Ai2050-OpenOne/tests/glm5_temp/_audit_flow.txt')
lines = []
now = time.time()

def walk(d):
    return sorted([p for p in os.scandir(d)], key=lambda e: e.stat().st_mtime, reverse=True) if d.is_dir() else []

# 1. result dirs
for sub in ['tests/gpt5/result', 'tests/glm5/result', 'tests/gpt5/result/routine', 'tests/gpt5/result/routine-work', 'tests/gpt5_temp', 'tests/gpt5']:
    d = ROOT / sub
    if not d.exists():
        lines.append(f'{sub}: MISSING'); continue
    ents = walk(d)
    n30 = sum(1 for e in ents if now - e.stat().st_mtime < 30 * 86400)
    n7 = sum(1 for e in ents if now - e.stat().st_mtime < 7 * 86400)
    lines.append(f'{sub}: entries={len(ents)} modified7d={n7} modified30d={n30}')
    for e in ents[:25]:
        lines.append(f'    {time.strftime("%Y-%m-%d", time.localtime(e.stat().st_mtime))}  {e.name}')

# 2. result dirs containing archive markers
res = ROOT / 'tests/gpt5/result'
marks = ['archive-files.json', 'server-receipt.json', 'conclusion.json', 'case_results.jsonl', 'result.json', 'preflight.json', 'review.json', 'reproducibility.json', 'provenance.json', 'artifacts.json']
cnt = {m: 0 for m in marks}
prov5 = 0
total = 0
withprov = 0
nores = []
for e in walk(res):
    if not e.is_dir():
        continue
    total += 1
    names = set(os.listdir(e.path))
    for m in marks:
        if m in names:
            cnt[m] += 1
    if 'result.json' in names:
        try:
            j = json.loads((Path(e.path) / 'result.json').read_text(encoding='utf-8'))
            p = j.get('provenance')
            if isinstance(p, dict) and all(k in p for k in ('git_sha', 'git_dirty', 'model_path', 'model_revision', 'seed')):
                withprov += 1
            else:
                nores.append(e.name)
        except Exception as ex:
            nores.append(e.name + ' <parse err>')
lines.append('')
lines.append(f'tests/gpt5/result dirs={total}')
lines.append('marker counts: ' + json.dumps(cnt))
lines.append(f'result.json with 5-field provenance={withprov}; result.json without={len(nores)}')
for n in nores[-40:]:
    lines.append('    no-prov: ' + n)

# 3. tools scripts referencing archive runner
tools = ROOT / 'tools'
py = list(tools.glob('*.py'))
pat = re.compile(r'run_routine_test|test_archive|archive_plan|archive-plan|preflight|write_result|AI2050_TEST_WORK_DIR')
hit = {}
for p in py:
    t = p.read_text(encoding='utf-8', errors='ignore')
    ks = sorted(set(pat.findall(t)))
    if ks:
        hit[p.name] = ks
lines.append('')
lines.append(f'tools/*.py={len(py)}; referencing archive/provenance={len(hit)}')
for k in sorted(hit):
    lines.append(f'    {k}: {hit[k]}')

# 4. result dirs of PAT line (tools/pat_*) and whether they are archived
lines.append('')
lines.append('routine records (tests/gpt5/result/routine/*):')
for e in walk(ROOT / 'tests/gpt5/result/routine'):
    rv = Path(e.path) / 'review.json'
    if rv.exists():
        try:
            j = json.loads(rv.read_text(encoding='utf-8'))
            keys = {k: j.get(k) for k in ('server_run_id', 'archive_state', 'readback_verified', 'status', 'title', 'phase', 'decision', 'started_at', 'ended_at')}
            lines.append(f'    {e.name}: {json.dumps(keys, ensure_ascii=False)}')
        except Exception as ex:
            lines.append(f'    {e.name}: review parse err {ex}')

OUT.write_text('\n'.join(lines), encoding='utf-8')

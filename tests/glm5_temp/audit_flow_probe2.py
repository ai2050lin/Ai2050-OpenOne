"""Read-only audit probe 2: MEMO snapshots, glm5 routine archive states, ledger, provenance default dir."""
import os, json, time, re
from pathlib import Path

ROOT = Path('D:/AI2050/Ai2050-OpenOne')
OUT = ROOT / 'tests/glm5_temp/_audit_flow2.txt'
L = []

# 1. MEMO snapshots
for p in sorted((ROOT / 'research/gpt5/docs').glob('AGI_GPT5_MEMO*')):
    st = p.stat()
    heads = []
    try:
        with p.open('rb') as f:
            data = f.read()
        text = data.decode('utf-8', errors='ignore')
        heads = re.findall(r'^## Phase (\d+):.*\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\]', text, flags=re.M)
    except Exception as ex:
        heads = [('ERR', str(ex))]
    nums = [int(h[0]) for h in heads if str(h[0]).isdigit()]
    L.append(f'{p.name}: bytes={st.st_size} mtime={time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))} phase_headings={len(heads)} first={heads[0] if heads else None} last={heads[-1] if heads else None}')
    if nums:
        missing = [n for n in range(min(nums), max(nums) + 1) if n not in set(nums)]
        L.append(f'    gaps={len(missing)} sample={missing[:15]}')
for name in ['AGI_GLM5_MEMO.md', 'AGI_GLM5_MEMO_SUMMARY.md', 'AGI_CLAUDE_MEMO.md']:
    p = ROOT / 'research/glm5/docs' / name
    if not p.exists():
        p = ROOT / 'research/claude/docs' / name
    if p.exists():
        text = p.read_bytes().decode('utf-8', errors='ignore')
        heads = re.findall(r'^##+ Phase[ -]?(\d+[a-z]?)[:：].*?(\d{4}-\d{2}-\d{2} \d{2}:\d{2})', text, flags=re.M)
        L.append(f'{p.relative_to(ROOT)}: bytes={p.stat().st_size} mtime={time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))} headings={len(heads)} first={heads[0] if heads else None} last={heads[-1] if heads else None}')

# 2. glm5 routine archive states
for sub in ['tests/glm5/result/routine', 'tests/gpt5/result/routine']:
    d = ROOT / sub
    if not d.exists():
        L.append(f'{sub}: MISSING'); continue
    ents = sorted([e for e in os.scandir(d) if e.is_dir()], key=lambda e: e.stat().st_mtime)
    states = {}
    rows = []
    for e in ents:
        rv = Path(e.path) / 'review.json'
        if not rv.exists():
            states['no_review'] = states.get('no_review', 0) + 1
            continue
        try:
            j = json.loads(rv.read_text(encoding='utf-8'))
        except Exception:
            states['parse_err'] = states.get('parse_err', 0) + 1
            continue
        k = (j.get('status'), j.get('archive_state'))
        states[k] = states.get(k, 0) + 1
        rows.append((time.strftime('%Y-%m-%d', time.localtime(e.stat().st_mtime)), e.name[:24], j.get('status'), j.get('archive_state'), (j.get('archive_error') or '')[:140]))
    L.append(f'\n{sub}: dirs={len(ents)} states={ {str(k): v for k, v in states.items()} }')
    for r in rows[-30:]:
        L.append('    ' + ' | '.join(str(x) for x in r))

# 3. pending_upload work dirs with size
wd = ROOT / 'tests/gpt5/result/routine-work'
for e in sorted(os.scandir(wd), key=lambda e: e.stat().st_mtime) if wd.exists() else []:
    tot = 0
    n = 0
    for dp, dn, fn in os.walk(e.path):
        for f in fn:
            try:
                tot += os.path.getsize(os.path.join(dp, f)); n += 1
            except OSError:
                pass
    L.append(f'routine-work {e.name[:30]}: files={n} bytes={tot}')

# 4. ledger
led = ROOT / 'research/gpt5/atlas/atlas_ledger.json'
if led.exists():
    try:
        j = json.loads(led.read_text(encoding='utf-8'))
        L.append(f'\nledger type={type(j).__name__} keys={list(j.keys())[:12] if isinstance(j, dict) else None} bytes={led.stat().st_size}')
        seq = None
        if isinstance(j, dict):
            for k in ('entries', 'records', 'items', 'ledger', 'rows'):
                if isinstance(j.get(k), list):
                    seq = j[k]; break
        elif isinstance(j, list):
            seq = j
        if seq:
            L.append(f'ledger n={len(seq)} last={json.dumps(seq[-1], ensure_ascii=False)[:900]}')
            srv = sum(1 for r in seq if isinstance(r, dict) and 'server_run_id' in json.dumps(r))
            L.append(f'ledger entries mentioning server_run_id={srv}')
    except Exception as ex:
        L.append(f'ledger err {ex}')

# 5. provenance default dir
pv = ROOT / 'tools/provenance.py'
L.append('\n--- tools/provenance.py ---')
L.append(pv.read_text(encoding='utf-8', errors='ignore')[:3500])

# 6. rules registry location + where PAT results live
for sub in ['research/gpt5/atlas', 'research/gpt5/docs', 'research/gpt5']:
    d = ROOT / sub
    if d.exists():
        ents = sorted(os.scandir(d), key=lambda e: e.stat().st_mtime, reverse=True)
        L.append(f'\n{sub}: n={len(ents)}')
        for e in ents[:14]:
            L.append(f'    {time.strftime("%Y-%m-%d", time.localtime(e.stat().st_mtime))} {e.name}{"/" if e.is_dir() else ""} {e.stat().st_size if e.is_file() else ""}')

OUT.write_text('\n'.join(L), encoding='utf-8')

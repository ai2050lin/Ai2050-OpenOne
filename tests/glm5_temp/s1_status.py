"""Read-only status probe: concurrent run state, latest phases, git changes, backlog detail."""
import os, re, json, glob, time, subprocess
R = 'D:/AI2050/Ai2050-OpenOne'
out = []
now = time.time()
out.append('now=' + time.strftime('%m-%d %H:%M:%S', time.localtime(now)))

# 1. active run
for p in glob.glob(R + '/tests/gpt5/result/routine-work/run-ss287sjf/*'):
    if os.path.isfile(p):
        out.append('  %s %9d %s' % (time.strftime('%H:%M:%S', time.localtime(os.path.getmtime(p))), os.path.getsize(p), os.path.basename(p)))
rv = R + '/tests/gpt5/result/routine/run-ss287sjf/review.json'
if os.path.isfile(rv):
    d = json.load(open(rv, encoding='utf-8'))
    out.append('  review: status=%s archive_state=%s' % (d.get('status'), d.get('archive_state')))
for n in ('conclusion.json', 'output.log'):
    p = R + '/tests/gpt5/result/routine-work/run-ss287sjf/' + n
    if os.path.isfile(p):
        s = open(p, encoding='utf-8', errors='replace').read()
        out.append('  --- %s (%d bytes) tail ---' % (n, len(s)))
        out.append(s[-1800:])

# 2. any python process writing recently in routine-work dirs (last 20 min)
recent = []
for d in glob.glob(R + '/tests/gpt*/result/routine-work/*'):
    newest = 0
    for f in glob.glob(d + '/**/*', recursive=True):
        if os.path.isfile(f):
            newest = max(newest, os.path.getmtime(f))
    if now - newest < 1200:
        recent.append('%s  %s' % (time.strftime('%H:%M:%S', time.localtime(newest)), os.path.basename(d)))
out.append('recent routine-work dirs (20 min): ' + json.dumps(recent))

# 3. latest phase headings in all MEMO files
for p in glob.glob(R + '/research/*/docs/AGI_*MEMO*.md'):
    if 'SUMMARY' in p or re.search(r'AGI_GPT5_MEMO_\d+', p) or '.bak' in p or '.snap' in p:
        continue
    text = open(p, encoding='utf-8', errors='ignore').read()
    hs = re.findall(r'^## Phase (\d+): (.*?) \[(\d{4}-\d\d-\d\d \d\d:\d\d)\]', text, flags=re.M)
    out.append('%s: n=%d last3=%s' % (os.path.relpath(p, R), len(hs), hs[-3:]))

# 4. git summary
def git(*a):
    r = subprocess.run(['git', '-c', 'safe.directory=D:/AI2050/Ai2050-OpenOne', '-C', R] + list(a), capture_output=True, text=True, encoding='utf-8', errors='replace')
    return (r.stdout or '') + (r.stderr or '')
lines = [l for l in git('status', '--porcelain').splitlines() if l.strip()]
out.append('git status lines=%d modified=%d untracked=%d' % (len(lines), sum(1 for l in lines if not l.startswith('??')), sum(1 for l in lines if l.startswith('??'))))
out.append('HEAD=' + git('log', '-1', '--pretty=format:%h %ad %s', '--date=format:%m-%d %H:%M').strip())

# 5. backlog detail
def walk(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + '.' + k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + '[%d]' % i)
    else:
        yield path, obj
for root in ('tests/glm5/result/routine', 'tests/gpt5/result/routine'):
    for d in sorted(glob.glob(R + '/' + root + '/*')):
        p = d + '/review.json'
        if not os.path.isfile(p):
            continue
        try:
            raw = open(p, encoding='utf-8').read()
            doc = json.loads(raw)
        except Exception as e:
            out.append('  BAD %s %s' % (os.path.basename(d), e)); continue
        flat = dict(walk(doc))
        arch = {k: v for k, v in flat.items() if re.search(r'archive|upload|state|server_run', k, re.I)}
        bad = json.dumps(arch, ensure_ascii=False)
        if 'server_verified' in bad or not bad.strip('{}'):
            continue
        out.append('%s | %s | script=%s | %s' % (os.path.basename(d)[:28], os.path.basename(root) + '/' + os.path.basename(root)[:5], doc.get('script'), bad[:900]))
open(R + '/tests/glm5_temp/_s1_status.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('ok', len(out))

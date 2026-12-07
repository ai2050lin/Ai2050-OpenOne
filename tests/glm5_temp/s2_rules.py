"""Read-only: env credential presence (no values printed), rules ledger structure, server rules source."""
import os, json, re, glob
R = 'D:/AI2050/Ai2050-OpenOne'
out = []
for k in ('AI2050_RESEARCH_ADMIN_TOKEN', 'AI2050_DIST_ADMIN_TOKEN', 'AI2050_RESEARCH_SESSION', 'AI2050_FLEET_EXTERNAL_PARTICIPATION'):
    out.append('env %s: %s' % (k, 'SET len=%d' % len(os.environ.get(k, '')) if os.environ.get(k) else 'unset'))

p = R + '/data/rules/ledger.json'
raw = open(p, encoding='utf-8').read()
doc = json.loads(raw)
out.append('ledger top keys=%s bytes=%d' % (list(doc.keys()) if isinstance(doc, dict) else type(doc), len(raw)))
rules = doc.get('rules') if isinstance(doc, dict) else doc
out.append('n_rules=%d' % len(rules))
from collections import Counter
out.append('ids prefix=%s' % dict(Counter(r['id'].rsplit('-', 1)[0] for r in rules)))
out.append('status=%s' % dict(Counter(r.get('status') for r in rules)))
out.append('scope.model=%s' % dict(Counter((r.get('scope') or {}).get('model') for r in rules)))
ids = {}
for r in rules:
    pre = r['id'].rsplit('-', 1)[0]
    m = re.search(r'(\d+)$', r['id'])
    num = int(m.group(1)) if m else 0
    out.append('  id=%s domain=%s status=%s model=%s' % (r['id'], r.get('domain'), r.get('status'), (r.get('scope') or {}).get('model')))
    ids[pre] = max(ids.get(pre, 0), num)
out.append('max num per prefix=%s' % ids)
out.append('rule keys (union)=%s' % sorted({k for r in rules for k in r}))
ex = [r for r in rules if r['id'] in ('R-MET-29', 'R-MTH-32')]
out.append(json.dumps(ex, ensure_ascii=False, indent=1)[:4000])
meta = {k: v for k, v in doc.items() if k != 'rules'} if isinstance(doc, dict) else {}
out.append('meta=%s' % json.dumps(meta, ensure_ascii=False)[:1500])
# evidence field shapes
ev = Counter()
for r in rules:
    for e in r.get('evidence') or []:
        ev[tuple(sorted(e.keys()))] += 1
out.append('evidence key shapes=%s' % dict(ev))
# other files in data/rules
for f in sorted(glob.glob(R + '/data/rules/*')):
    out.append('  %s %d' % (os.path.basename(f), os.path.getsize(f) if os.path.isfile(f) else -1))
open(R + '/tests/glm5_temp/_s2_rules.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('ok')

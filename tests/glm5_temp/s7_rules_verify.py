"""Verify the repaired ledger: counts, new ids exactly once, and that the center's overview() loads it."""
import json, sys
from collections import Counter
from pathlib import Path
ROOT = Path('D:/AI2050/Ai2050-OpenOne')
sys.path.insert(0, str(ROOT))
d = json.loads((ROOT / 'data/rules/ledger.json').read_text(encoding='utf-8'))
ids = Counter(r['id'] for r in d['rules'])
out = ['rules=%d version=%s dup_ids=%s' % (len(d['rules']), d.get('version'), [k for k, v in ids.items() if v > 1]),
       'status=%s' % dict(Counter(r['status'] for r in d['rules'])),
       'models=%s' % dict(Counter((r.get('scope') or {}).get('model') for r in d['rules'])),
       'new=%s' % {k: (ids[k], by['title'][:22]) for k in ('R-MLP-26', 'R-MLP-27', 'R-MET-43', 'R-MET-44', 'R-MTH-34')
                 for by in [next(r for r in d['rules'] if r['id'] == k)]}]
b = json.loads((ROOT / 'data/rules/ledger.json.bak_pre_q14_20261130').read_text(encoding='utf-8'))
out.append('backup: rules=%d version=%s model_scope=%s' % (len(b['rules']), b['version'], b['model_scope']))
out.append('first 128 rules unchanged vs backup: %s' % (d['rules'][:128] == b['rules']))
from server import rule_ledger_service as s
ov = s.overview()
out.append('overview(): available=%s total=%s by_status=%s model_scope=%s' % (ov['available'], ov['counts']['total'], ov['counts']['by_status'], ov['model_scope']))
hit = s.check('14B 色名先验 换答 绿')['hits'][:2]
out.append('check(色名先验) top: %s' % [(h['id'], h['status'], h['similarity']) for h in hit])
hit = s.check('BF16 写入剂量 失配')['hits'][:2]
out.append('check(写入剂量) top: %s' % [(h['id'], h['status'], h['similarity']) for h in hit])
md = (ROOT / 'data/rules/LEDGER.md').read_text(encoding='utf-8')
out.append('LEDGER.md contains new ids: %s' % {k: ('### %s ' % k) in md for k in ('R-MLP-26', 'R-MLP-27', 'R-MET-43', 'R-MET-44', 'R-MTH-34')})
(ROOT / 'tests/glm5_temp/_rules_verify.txt').write_text('\n'.join(out), encoding='utf-8')
print('\n'.join(out))

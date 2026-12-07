"""Independently re-evaluate the primary single-unit predictions from archived JSON."""
import json
from collections import Counter
from pathlib import Path
import numpy as np

folder=Path('tests/gpt5/result/white_u5187_source_transfer_v2')
report=json.loads((folder/'conclusion.json').read_text(encoding='utf8'))
freeze=json.loads((folder/'fit-freeze.json').read_text(encoding='utf8'))
rows=[json.loads(s) for s in (folder/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
print('technical',report['technical'],'controls',len(freeze['controls']),freeze['eligible_controls'])
for s in ('fit','test'):
    for f in (0,1):
        rs=[r for r in rows if r['split']==s and r['frame']==f]
        print(s,f,sum(r['eligible'] for r in rs),sum(r['eligible'] and r['shape_ok'] for r in rs),Counter(k for r in rs for k in r['reasons']))
if report['panels']:
    for key,s in report['panels'].items():
        frame,site,arm=map(int,key.split('/'))
        if 'reason' in s:
            print(key,s['reason']);continue
        use=[r for r in rows if r['eligible'] and r['frame']==frame and r['split']=='test' and (arm==1 or r['shape_ok'])]
        get=lambda r,k:r['values'][k][1][site][0]
        delta=np.array([get(r,0)-get(r,arm) for r in use])
        par=freeze['fit'][f'{site}/{arm}']
        assert sum(delta*par['sign'][0]>0)==s['hits']
        print(key,'source',s['hits'],len(use),s['sign'],s['chance_p'],s['matched'],s['passed'])
        if 'prediction' in s:
            truth=np.array([r['target'] for r in use])
            pred=delta*par['slope'][0]+par['intercept'][0]
            assert np.allclose(pred,[r['prediction'][str(site)] for r in use])
            assert np.isclose(np.abs(pred-truth).mean(),s['prediction']['constant']['mae'])
            print('preference',s['prediction'])
    for r in [next(x for x in rows if x['split']=='test' and x['eligible'] and x['frame']==0),
              max((x for x in rows if x['split']=='test' and '2' in x.get('prediction',{})),key=lambda x:abs(x['prediction']['2']-x['target']))]:
        print('example',r['noun'],r['frame'],r['answers'],[v[1][2][0] for v in r['values']],r['target'],r.get('prediction'))

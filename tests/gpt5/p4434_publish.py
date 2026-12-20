"""Package already archived records for local display without re-estimating effects."""
from p4434_audit import *
import numpy as np,base64
check_write(D,90*2**20)
runs=read(D/'verified-runs.json')['records']
def folder(tag):
    r=next(x for x in runs if x['tag']==tag)
    assert r['archive_state']=='server_verified' and r['readback_verified']
    p=BASE/r['folder']
    assert read(p/'server-receipt.json')['manifest_sha256']==r['manifest_sha256']
    return p
def pull(tag):
    p=folder(tag)
    report=read(p/'conclusion.json')
    q=read(p/'questions.json');a=[json.loads(l) for l in (p/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    rows=q['cases']
    assert all(o['id']==r['case_id'] for r,o in zip(rows,a,strict=True))
    return p,report,rows,a
d=dict(pilots={m:read(folder(m+'_pilot1')/'conclusion.json') for m in ['q14','gem','glm']},
      files={r['tag']:'../'+r['folder']+'/' for r in runs})
p,d['relay'],rows,answers=pull('q14_relay2')
d['trials']=[]
for i in range(0,len(rows),42):
    v={k:rows[i][k] for k in ('fid','init','names','order','split')}
    v['data']=[dict(mid=rows[j]['mid'],goal=[x['gold'] for x in answers[j:j+3]],
             answer=[x['winner'] for x in answers[j:j+3]],text=rows[j]['text']) for j in range(i,i+42,3)]
    d['trials'].append(v)
assert d['trials'][96]['fid']=='048-0'
with np.load(p/'relay.npz') as f:
    v=f['trace'];assert v.shape==(41,14,3,5120) and v.dtype==np.uint16
    d['field']=[base64.b64encode(v[:,j,k].astype('<u2').tobytes()).decode('ascii') for j in range(14) for k in range(3)]
p,d['serial'],rows,answers=pull('q14_serial1')
d['cont']=[dict(text=r['text'],goal=r['truth']['text'],initial_text=r['stale']['text'],names=r['names'],order=r['output'],
                  **{k:v for k,v in a.items() if k!='steps'}) for r,a in zip(rows,answers)]
p,d['cipher'],rows,answers=pull('q14_cipher1')
d['words']=[dict(text=r['text'],src=r['input'],dest=r['output'],arm=r['arm'],**a) for r,a in zip(rows,answers)]
d['state']=read(folder('q14-perm')/'conclusion.json')
d['key']=read(folder('q14_key1')/'conclusion.json')
d['slots']=read(folder('q14-slots')/'conclusion.json')
p,d['restore'],rows,answers=pull('q14_restore2')
d['restored']=[dict(text=r['text'],names=r['names'],init=r['init'],mid=r['mid'],**a) for r,a in zip(rows,answers)]
s=json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':'))
(D/'exchange-data.js').write_text('window.RESULTS='+s+';',encoding='utf8')
print('Offline views: 42 native fields,',len(d['trials']),'scenes,',len(d['cont']),'strings,',len(d['words']),'code questions')

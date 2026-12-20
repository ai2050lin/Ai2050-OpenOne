"""Offline rendering data only. No new estimates. Display exact archived records and native BF16 bits."""
from p4433_audit import *
import base64
import numpy as np
check_write(D,40*2**20)
records=read(D/'verified-runs.json')['records']
def work(tag):
    row=next(r for r in records if r['tag']==tag)
    assert row['archive_state']=='server_verified' and row['readback_verified']
    path=BASE/row['folder']
    assert read(path/'server-receipt.json')['manifest_sha256']==row['manifest_sha256']
    return path
def report(tag):return read(work(tag)/'conclusion.json')
def lines(tag):
    return [json.loads(l) for l in (work(tag)/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
d=dict(unit=report('q14_unit2'),bias=report('q14-bias'),prior=report('q14-prior'),readout=report('q14-readout'),audit=report('q14-notes'),
       generate=report('q14_generate1'),folders={r['tag']:'../'+r['folder']+'/' for r in records},
       notes=lines('q14_generate1'),cards=[],models={})
for r,b in zip(lines('q14-readout'),lines('q14-bias'),strict=True):
    assert r['id']==b['family']
    d['cards'].append(dict(**r,**b))
for m in ['q14','gem','glm']:
    tag=m+'_transfer1';folder=work(tag)
    rows=read(folder/'questions.json')['cases']
    with np.load(folder/'transfer.npz',allow_pickle=False) as f:
        a=f['trace']
        assert a.dtype==np.uint16 and a.ndim==3 and a.shape[1]==7
        trace=base64.b64encode(a.astype('<u2').tobytes()).decode('ascii')
    groups=[]
    predictions=lines(tag)
    assert len(predictions)==len(rows)
    for k in range(0,len(rows),21):
        g=rows[k]
        assert all(rows[i]['case_id']==predictions[i]['case_id'] for i in range(k,k+21))
        assert d['notes'][k//21*2]['case_id']==g['fid']+'ST'
        groups.append(dict(fid=g['fid'],names=g['names'],init=g['init'],split=g['split'],order=g['order'],
                      queries=[dict(pred=o['pred'],gold=o['gold']) for o in predictions[k:k+21]]))
    assert groups[128]['fid']=='16-0-0'
    d['models'][m]=dict(report=report(tag),cases=groups,shape=list(a.shape),trace=trace)
s=json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False)
(D/'binding-data.js').write_text('window.REPORT='+s+';',encoding='utf8')
print('3 traces, 384 color trials, 256 paired orders, 512 generated notes, bytes',len(s.encode('utf8')))

from p4434_cipher_design import *
import numpy as np,os,io
from unittest.mock import patch
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4434_cipher as p
t=tok_for(MODELS['q14'])
rows=list(records(t))
assert len(rows)==5376
for r in rows:
    if r['arm'] in ('replace','lookup'):
        assert r['red_code']!=0 and r['input']!=r['output']
        assert '「红」色记作「'+C[r['red_code']]+'」' in r['text']
    assert r['input'] in r['text']
x=np.tile(np.eye(4)[[r['gold'] for r in rows]],(1,2))
d={k:x for k in ['base','fpbase','noop','scalar','gate1','up1','gate64','random64']+['control'+str(i) for i in range(1,9)]}
d.update(off=x+np.array([.1,0,0,0,.1,0,0,0]),axis=np.zeros(8),z=np.full((len(x),1),16256,np.uint16),kl=np.ones(len(x)))
d['fpoff']=d['off']
cfg=dict(beta_red=.1,beta_weight=.01,arms=ARMS)
with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO()):
    q=p.summarize(rows,cfg,d)
    assert q['lock']['replace']['bias'] and q['confirm']['lookup']['bias']
    assert q['lock']['literal']['n']==512 and not q['lock']['literal']['bias']
    assert q['disc']['tag']['acc']==128
    d['off']=x
    assert not p.summarize(rows,cfg,d)['lock']['replace']['bias']
print('selection, actor/color code, strict score, balanced n, contrast true/false OK')

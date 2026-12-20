"""In-memory generation fixture with true and divergent paths, no model or real outputs."""
import os,io,numpy as np
from unittest.mock import patch
from p4434_serial_design import *
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4434_serial as p
t=tok_for(MODELS['q14'])
rows=list(serial(t,1));assert len(rows)==1680
T=p.schema(rows);assert T.shape==(560,83)
ci=[t.encode(c,add_special_tokens=False).ids[0] for c in C]
cfg=dict(forms=FORM,answers=ci,limit=7)
z=np.zeros((560,83,10))
z[:,:,4]=T;z[:,:,6]=2
for i in range(len(T)):
    g=rows[i*3:i*3+3];tr=p.build(g);assert len(tr[-1][0])==83
    for start,n in [(0,4),(8,6),(20,30)]:
        z[i,start:start+n,8]=1
    for j,c in enumerate(g[0]['target']):
        z[i,-3+j,C.index(c)]=1;z[i,-3+j,4]=ci[C.index(c)]
    for k,c in enumerate(ci):z[i,T[i]==c,k]=1
with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO()):
    ids,out=p.decode_all(None,t,rows,cfg,z);r=p.evaluate(rows,cfg,t,z,ids,out)
    assert r['lock']['scores']['compact']['swap']['complete']==128
    assert r['lock']['scores']['named']['swap']['conditional']==128
    assert r['confirm']['scores']['separated']['explicit']['formatted']==64
    assert r['lock']['calibrated'] and not r['lock']['positive']
    z[:,0:4,4]=T[:,4:8]
    z[:,8,4]=ci[0]+1
    def other(e,rows,keys,ids,cfg,step):
        ans=np.zeros((len(keys),10));ans[:,4]=t.encode('」',add_special_tokens=False).ids[0]
        return ans
    with patch.object(p,'more',other):ids,out=p.decode_all(None,t,rows,cfg,z)
    r=p.evaluate(rows,cfg,t,z,ids,out)
    assert r['lock']['positive'] and r['lock']['scores']['compact']['swap']['copy_if_single']==128
print('sequential path, punctuation, slot positions, divergence and paired scoring OK')

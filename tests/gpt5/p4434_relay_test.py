from p4434_relay_design import *
import os,io,numpy as np
from unittest.mock import patch
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4434_relay as p
t=tok_for(MODELS['q14']);r=material(t,1);n=len(r)//42;assert n==224 and r[192*21]['fid']=='048-0'
first,kept=p.prefix_layout(r)
assert r[first*42]['fid']=='048-0' and len(kept)*n==n*2*3
for i in range(0,len(r),21):
    e=p.branch(r[i+18:i+21]);j=p.branch(r[i+3:i+6]);c=r[i+18]['cut']
    assert j[0]==e[0][c:] and np.array_equal(j[2],e[2][c:,c:])
    assert not e[2][c:,:c].any()
z=np.zeros((len(r),8));z[:,:4]=np.eye(4)[[x['gold'] for x in r]]
z.reshape(n,2,7,3,8)[:,:,[0,2]]=0
with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO()):
    q,w=p.analyze(r,dict(arms=A,answers=[0,1,2,3]),z,np.ones((n,2,7,3,3)),np.ones((n,2,3,4)))
    assert q['lock']['reset'] and q['confirm']['history'] and q['lock']['table']['fresh']['j6']==128
    assert q['lock']['table']['direct']['j6']==0
print('paired correctness/anchors/shifted causal graph OK')

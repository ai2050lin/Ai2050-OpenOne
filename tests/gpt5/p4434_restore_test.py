from p4434_restore_design import *
import os,io,torch,numpy as np
from unittest.mock import patch
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4434_restore as p
p.t=torch
rows=list(panel(tok_for(MODELS['q14'])))
assert len(rows)==672
for j in range(0,len(rows),3):
    b=p.cases(rows[j:j+3])
    assert all(np.array_equal(u[2][u[3][0][-1]].sum(),b[1][2][u[3][0][-1]].sum()+1) for u in b[3:6])
y=torch.randn(12,24,4,8);ix=torch.tensor([[8,13,23]]*12)
prob=torch.randn(12,3,24).softmax(-1);v=torch.randn(12,24,8)
r,Q=p.replace(y,ix,1,prob,v)
assert torch.equal(r[9,ix[9],1],y[2,ix[2],1]) and torch.equal(r[10,ix[10],2],y[2,ix[2],2])
assert torch.equal(r[:6],y[:6]) and torch.equal(r[11,ix[11],1],y[1,ix[1],1])
assert torch.allclose(r[7,ix[7],1],prob[2]@v[1]) and torch.allclose(r[8,ix[8],1],prob[1]@v[2])
z=np.zeros((112,2,12,3,8));gold=np.array([r['gold'] for r in rows]).reshape(112,2,3)
mid=np.array([[C.index(k) for k in r['mid']] for r in rows[::3]]).reshape(112,2,3)
z[:,:,:,:,:4]=np.eye(4)[mid][:,:,None];z[:,:,[0,2,3,7,9],:,:4]=np.eye(4)[gold][:,:,None]
with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO()):
    x=p.summarize(rows,dict(arms=ARMS,answers=[1,2,3,4]),z)
    assert x['lock']['head'] and x['confirm']['token'] and x['confirm']['pattern']
    assert x['lock']['qk'] and not x['lock']['vo']
print('mask budget, donor identity, sham, layer/role replacement and thresholds OK')

import io,os,torch,numpy as np
from unittest.mock import patch
from p4434_key_design import *
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4434_key as p
p.t=torch
t=tok_for(MODELS['q14']);rows=list(keyset(t));assert len(rows)==672
for j in range(0,len(rows),3):
    grid,start=p.block_cases(rows[j:j+3])
    assert all(x[2][start,:rows[j]['cut']].sum()==(i>0) for i,x in enumerate(grid))
x=torch.arange(1,12*3*2+1).reshape(12,3,2)
for i in range(2):
    y,e=p.edit(x,i)
    for j,d in enumerate(p.SCHEMA):
        if j==0:continue
        actual=x[j,d[i]] if d[i]>=0 else torch.zeros_like(x[j,0])
        assert torch.equal(y[j,d[2]],actual)
    assert e==0
z=np.zeros((112,2,12,3,8));gold=np.array([r['gold'] for r in rows]).reshape(112,2,3)
z[:,:,[1,3],:,:4]=np.eye(4)[gold][:,:,None]
mass=np.zeros((40,112,2,12,2,4));mass[5,:,:,3]=.5
with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO()):
    r=p.report(rows,dict(arms=KARMS),z,mass)
    assert r['lock']['valid'] and r['lock']['sufficient'] and not r['confirm']['value']
    assert r['confirm']['table']['k0zero']['cmd_layer'][5]==.5
    z[:,:,3]=0;r=p.report(rows,dict(arms=KARMS),z,mass)
    assert r['lock']['value'] and not r['confirm']['sufficient']
print('masks, new names, K/V/position map, axes and bootstrap OK')

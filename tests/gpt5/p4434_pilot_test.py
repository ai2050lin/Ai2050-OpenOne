from p4434_design import *
import os,io,numpy as np
from unittest.mock import patch
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4434_pilot as p
assert move("123","ST")=="231" and move("123","TS")=="312"
for m in MODELS.values():
    t=tok_for(m)
    rows=[r for g in groups() if g['split']=='disc' for fr in range(4) for r in tests(t,g,fr)]
    print(m,len(rows),max(len(p.tree(rows[i:i+15])[0]) for i in range(0,len(rows),15)))
z=np.zeros((len(rows),8));z[:,:4]=np.eye(4)[[x['gold'] for x in rows]]
cfg=dict(answers=[1,2,3,4])
with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO()):
    x=p.summarize(rows,cfg,z);assert x['selected']==0 and x['calibrated'] and min(x['j6'])==48
    z.reshape(-1,4,5,3,8)[:,0,2,:,:]=0
    x=p.summarize(rows,cfg,z);assert x['selected']==1 and x['three'][0][2]==0
    assert not p.summarize(rows,cfg,z*0)['calibrated']
print('ok')

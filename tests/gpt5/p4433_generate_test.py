"""Pure in-memory scoring tests, no model or research artifacts."""
from p4433_generate_design import *
import numpy as np, os
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4433_generate as a
rows,cfg=material_notes()
n=len(rows)
mid=np.array([r['mid'] for r in rows])
y=np.array([r['gold'] for r in rows])
for r in rows:
    t=r['mid'][:]
    i=1 if r['program']=='ST' else 0
    t[i],t[i+1]=t[i+1],t[i]
    assert t==r['gold']
g=np.zeros((n,3,7));g[:,:,4]=np.array(cfg['answers'])[mid]
f=np.zeros((n,3,8));f[:,:,:4]=np.eye(4)[mid]
z=np.zeros((n,6,3,8));z[:,2,:,:4]=np.eye(4)[y]
r,c,p,h=a.summary(rows,cfg,g,f,z)
assert c and r['lock']['exact']==256 and r['confirm']['passed'] and r['lock']['table']['generated']['joint']==128
assert r['lock']['table']['stale']['joint']==0 and r['lock']['forced']==[128,128]
t=a.groups(rows,cfg,g[:,:,4].astype(int),h)
assert len(t)==n*6 and all(t[i+2]==t[i+3]==t[i+5] for i in range(0,len(t),6))
assert all(t[i]==rows[i//6]['direct'] for i in range(0,len(t),6))
print('max nodes',max(len(a.tree([dict(ids=x,pos=[len(x)-1]) for x in b])[0]) for b in t))
g[:,0,4]=cfg['blank'];f[:]=0
r,c,p,h=a.summary(rows,cfg,g,f,z)
assert not c and r['disc']['well']==0 and (h==-1).all()
assert a.groups(rows,cfg,g[:,:,4].astype(int),h)[1]==a.groups(rows,cfg,g[:,:,4].astype(int),h)[3]
print('ok')

"""In-memory mask, target and ridge tests. No real results or model runs."""
from p4433_transfer_design import *
import numpy as np,os,io
from unittest.mock import patch
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4433_transfer as a
for code in MODELS:
    rows,t=material(code)
    sizes=[]
    for i in range(0,len(rows),21):
        b=a.branches(rows[i:i+21]);sizes.append(len(b[0][0]))
        for _,_,mask,index in b:
            assert not (mask&~b[0][2]).any()
            assert np.array_equal(mask[index[3][5]],b[0][2][index[3][5]])
    print(code,len(rows),'max tree',max(sizes))
n=len(rows)//21
z=np.zeros((n,4,7,3,8))
y=np.array([r['gold'] for r in rows]).reshape(n,7,3)
z[...,:4]=np.eye(4)[y][:,None]
z[:,3]=0
route=np.zeros((n,4,7,3,3))
with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO()):
    r,c,d,j=a.summarize(rows,z,route,dict(answers=list(range(4)),arms=['both','names','tail','neither'],colors=C))
    assert c and r['lock']['local_gate'] and r['lock']['n']==128
    assert r['lock']['table']['both']['preserved']==512
    assert r['lock']['table']['both']['contrast'][2]==[1.,1.,1.]
    assert not r['lock']['table']['neither']['j6']
x=np.random.default_rng(0).normal(size=(n,2,256))
fit,m=a.fit({'test':x},z,y,np.array([r['split'] for r in rows[::21]]))
assert m['test'].shape==(n,2,3,3,8)
print('causal isolation, paired future, sample sizes and ridge shape OK')

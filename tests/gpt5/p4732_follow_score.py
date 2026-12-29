"""Post hoc verification of B36. Compare actual token endpoint with intermediate crossing."""
from p4732_score import *
A=R/'follow'
for name,h in read(A/'done.json').items():assert sha(A/name)==h
for name,h in read(A/'seal.json').items():assert sha(ROOT/name)==h
S=np.load(A/'scores.npz');a=read(A/'arms.json');L=S['logits'].astype(float);T=S['tokens'][:,:,0]
r=read(A/'panel.json')['rows']
assert len(r)==388
assert np.isfinite(L).all()
m=L[:,:,9]-L[:,:,4]
out={}
for i,key in enumerate(a):
    def pair(u):return (u[12:].reshape(47,2,4)[:,:,3]-u[12:].reshape(47,2,4)[:,:,1])
    v=m[i]-m[1]
    out[key]=dict(apple=np.round(m[i,:12].reshape(3,4),4).tolist(),tokens=T[i,:12].reshape(3,4).tolist(),flip=int((T[i,12:]!=T[1,12:]).sum()),meanAbsGap=float(abs(pair(v)).mean()))
    if key.endswith('cut'):
        on=a.index(key[:-3]+'on')
        diff=(m[i]-m[1])-(m[on]-m[0])
        out[key]['interaction']=float(abs(diff[12:]).mean())
        out[key]['appleDiff']=np.round(diff[:4],4).tolist()
    if key in ['base','off','35Mcut','36Mcut','37Mcut','36Mswap','36Acut']:print(key,out[key])
write(A/'results.json',out)
with (A/'effects.csv').open('w',encoding='utf8',newline='')as f:
    w=csv.writer(f);w.writerow(['object','part','frame','arm','white','green','margin','top1'])
    for i,key in enumerate(a):
        for j,row in enumerate(r):w.writerow([row['name'],row['part'],row['frame'],key,L[i,j,9],L[i,j,4],m[i,j],T[i,j]])

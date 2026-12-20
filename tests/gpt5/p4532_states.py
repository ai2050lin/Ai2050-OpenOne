"""Build balanced support views. Retain both orders and compare prior matrices."""
import p4524_base
from p4532_base import *
def state32(q,log):
    m=sites31();docs=docs31();c=offsets31(docs);u=idx32()
    prev=panel28(S31);past=panel28(H31);pan={};rows=[];cases=[]
    names=[z['name'].lower()for z in docs];tokens=[z['ids'][z['start']:z['pos'][0]+1] for z in docs]
    def add(k,Y):
        need(Y.shape==(3,164,2,8208)and np.isfinite(Y).all(),'shape')
        A=Y[[0,2]].max(2).transpose(1,0,2)
        old=prev[k] if k in prev else past[k] if k in past else None
        err=float(abs(A-old).max())if old is not None else None
        need(err is None or err<1.e-6,'old '+k)
        pan[k]=Y;rows.append(dict(key=k,maxError=err,low=float(Y.min()),high=float(Y.max())))
        D=Y.reshape(-1,len(docs))[:,u.ravel()]
        need(abs(D-D.T).max()<1.e-6 and abs(D.diagonal()-1.).max()<1.e-6,'symmetry')
        for r in range(3):
            other=Y[np.arange(3)!=r].max((0,2))
            worst=other[np.arange(164)[:,None],u[r]].min(1)
            cases.append(dict(key=k,query=ROLE32[r],ownMean=float(worst.mean())))
        log(k,len(rows),14)
    for k,x in [('chars',[grams24(v)for v in names]),('tokens',tokens),('firstWord',[{v.split()[0]}for v in names]),
              ('lastWord',[{v.split()[-1]}for v in names])]:
        add(k,binary24([x[j] for j in u.ravel()],x).reshape(3,164,2,-1).astype(np.float32))
    for k,x in [('length',[len(y)for y in tokens]),('letters',[len(y)for y in names])]:
        a=np.array(x);b=a[u][...,None];add(k,(np.minimum(a,b)/np.maximum(a,b)).astype(np.float32))
    for l in (0,12,20):add('span'+str(l),sim32(means31(l,c),m))
    for k,l,p in [('name12',12,0),('both20',20,2),('last34',34,3)]:
        add(k,sim32(B17(fetch30(m['origin'],l,p)).astype(float),m))
    a=B17(arr31('b28_head')[:,768:896]).astype(float)
    b=B17(arr31('b30_head')[:,640:768]).astype(float)
    add('twoHeads',sim32(np.hstack([a,b]),m))
    add('z33',sim32(B17(arr31('b33_z')).astype(float),m))
    archive20(S32,**pan)
    return dict(limit='P4531 center fitted only on development A,C. Reused in all conditions. Cosine after centering normalized state, best order pooling deferred. First and last word controls on raw names only.'),cases,rows
if __name__=='__main__':stage32(S32,state32,SPEC32['align']+' Reconstruct P4531 similarities for historical support as well as both old supports, retaining all orders. Require 1e-6 on existing surfaces, symmetry and self matches.',[M32])

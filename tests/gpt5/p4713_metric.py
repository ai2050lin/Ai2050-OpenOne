"""Fit only on P4712. Predictions use paired inputs up to the chosen layer."""
from p4713_panel import *
import torch as t
from p4709_predict import lock
trainidx=np.where(((np.arange(1280)&4)!=0)&((np.arange(1280)&8)==0))[0]
T=len(trainidx)
# Flatten into opposite qualification pairs: [old, main focus zero, lex, frame, both].
def pair_features(x):
    x=x[:,-50:];u=t.nn.functional.normalize
    i=t.arange(len(x),device=x.device)
    item=x[:,[4,15,26]];mark=x[:,[1,12,23]]
    def match(v,w):
        return (u(v,dim=-1)*u(w,dim=-1)).sum(-1)
    a=match(item,x[:,39:40]);b=match(mark,x[:,35:36])
    def gram(z):
        h=u(z,dim=-1).transpose(0,1)
        return (h[:,:T]@h.transpose(1,2)).mean(0)
    tail=x[:,33:]
    base=x[:,[1,4,8,9,12,15,19,20,23,26,30,31,35,39]]
    role=t.cat([a,b,a*b,b-b[i^1]],-1)
    return gram(base[::2]),gram(tail[::2]),gram((tail[1::2]-tail[::2])),gram(role[::2,None])
def refer(j):
    return {'same':j^64,'lex':E+j,'frame':2*E+j,'joint':3*E+(j^64),'rename':j^2,'relation':j^1,'raw':3*E+(j^64)}
kinds=list(refer(0))
def loadbank(tag):
    f=prev/tag[0];ix=trainidx
    val=np.load(f/'test.npz');a=np.load(f/'arms.npz');sel=np.where((np.arange(1280)&4)!=0)[0].searchsorted(ix)
    D=val['K'][ix].astype(float)
    p=np.load(f/'test_source.npz');w=p['p'][ix].astype(float)
    L=w*(1-w)*val['S'][ix]*p['gap'][ix]
    dy=2*(a['midH'][sel].astype(float)-a['midV'][sel]-val['route'][ix])
    dy-=dy.mean(-1,keepdims=True)
    return D,L,dy
def op(k):
    h=k[:,:T]+.05*np.eye(T)
    q=np.linalg.solve(h,np.column_stack([k[:,T:],np.ones(T)]))
    return (q[:,:-1]+q[:, -1:]*(1-q[:,:-1].sum(0))/q[:,-1].sum()).T
def fit(tag,grams,f):
    D,L,Y=loadbank(tag)
    # Map direction to local attention proxy or centred H-V finite difference using old secants.
    X=D.reshape(T,-1);K=X@X.T
    A=np.linalg.inv(K+.05*np.mean(K.diagonal())*np.eye(T))
    B=L.reshape(T,-1);Lmap=A@(B@B.T)@A
    Fmap=(A@Y)@(A@Y).T
    def pred(d):
        i=np.arange(E);target=d[:E];n=np.linalg.norm(target,axis=-1,keepdims=True)
        src=np.stack([d[j]for j in refer(i).values()])
        src[:-1]*=n/np.maximum(1e-12,np.linalg.norm(src[:-1],axis=-1,keepdims=True))
        x=np.concatenate([target[None],src-target],0).reshape(1+len(kinds),E,-1)
        y=x@X.T
        sq=[(x*x).sum(-1)]+[np.maximum(0,((y@mat)*y).sum(-1)) for mat in (Lmap,Fmap)]
        return np.stack(sq),src
    out={}
    for k,g in grams.items():
        b,h,d,r=g
        kern=(b+h+d+r+d*r)/5.
        z=op(kern)
        dk=(z@X).reshape(-1,*D.shape[1:])
        values,src=pred(dk)
        out['gram'+k]=g
        out['d'+k]=dk.astype('float32')
        out['energy'+k]=values
    out.update(X=X.astype('float32'),local=Lmap,endpoint=Fmap)
    lock(f,'forecast',out,[f/'plan.json'])
    return out['d14']

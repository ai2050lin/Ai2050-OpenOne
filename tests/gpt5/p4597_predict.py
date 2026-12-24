"""Name-only predictions. No test endpoint or hidden state during fitting."""
from p4597_grad import *
def setup97():
    rr,n,d,c=pairs()
    i,j=pos(rr);mask=j<11
    dr=D96/'dev1/local'
    E=emb(dr,rr)[mask]
    i,j=i[mask],j[mask]
    fold=np.r_[groups(rr[:n]),np.full(len(rr)-n,-1)][i]
    H={k:raw(dr,k)[mask[:len(raw(dr,k))]] for k in [8,14,20]}
    need(len(H[8])==(fold>=0).sum(),'dev length')
    return rr,n,d,c,i,j,fold,E,H
def hist(x,i,j):
    h=np.zeros_like(x);s=np.zeros((i.max()+1,x.shape[1]),np.float32)
    for k in range(11):
        ix=np.flatnonzero(j==k);r=i[ix]
        h[ix]=s[r];s[r]=.65*s[r]+norm(x[ix])
    return h
def transition(i,j,fold,X,T,Y,local=False):
    pred=X.copy();m=len(T)
    if not local:h=hist(X,i,j);u=hist(T,i[:m],j[:m])
    for k in range(11):
        ii=np.flatnonzero(j==k);dev=ii[ii<m]
        if not len(ii):continue
        need(len(dev)>0,'unseen role')
        def kernel(a,b0):
            z=ip(a,T[dev])
            if local:return z
            v=ip(b0,u[dev]);return .5*z+.25*v+.25*z*v
        train=kernel(T[dev],None if local else u[dev])
        query=kernel(X[ii],None if local else h[ii])
        for f in np.unique(fold[ii]):
            idx=np.flatnonzero(fold[dev]!=f);sel=fold[ii]==f
            ref=dev[idx];new=ii[sel]
            need(len(ref)>0,'empty role')
            delta=Y[ref]-T[ref];mean=delta.mean(0)
            pred[new]+=mean
            if len(ref)>=10:
                mat=train[idx][:,idx]+.5*np.eye(len(idx),dtype=np.float32)
                w=la.solve(mat,query[sel][:,idx].T,assume_a='pos')
                pred[new]+=w.T@(delta-mean)
    need(np.isfinite(pred).all(),'finite')
    return pred
def gram(x,i,j,N,n):
    z=np.zeros((N,x.shape[1]),np.float32);G=np.zeros((N,N),np.float32)
    for k in range(11):
        idx=np.flatnonzero(j==k);r=i[idx]
        if not len(r):continue
        a=x[idx]-x[idx[r<n]].mean(0)
        z[r]+=a;G[np.ix_(r,r)]+=ip(a)
    s=G.diagonal().clip(min=1.e-6)**.5
    return (.5*(G/s[:,None]/s+ip(z))).astype(float)
def generate97(log,store=True):
    rr,n,d,c,i,j,f,E,H=setup97()
    m=len(H[8]);y=truth()
    U=np.load(D/'grad1/local/basis.npz')['active']
    def go(tag,X,T,Y,l=False):
        a=transition(i,j,f,X,T,Y,l)
        if store:np.save(D/(tag+'.npy'),a[m:])
        log(tag);return a
    a=go('in8',E,E[:m],H[8])
    b0=go('joint14',a,H[8],H[14])
    joint=go('joint20',b0,H[14],H[20])
    loc=go('local14',a,H[8],H[14],True)
    loc=go('local20',loc,H[14],H[20],True)
    direct=go('direct20',a,H[8],H[20])
    tail=E[np.r_[i[1:]!=i[:-1],True]]
    pred={};info={}
    for name,x in [('mean',None),('lex',None),('tail',None),('embed',E),('joint',joint),('direct',direct),('local',loc),('active',joint@U)]:
        if name=='mean':G=np.zeros((len(rr),len(rr)))
        elif name=='lex':G=string_kernel(rr)
        elif name=='tail':G=ip(tail).astype(float)
        else:G=gram(x,i,j,len(rr),n)
        pred[name],info[name]=solve96(G,rr,n,d,c,y)
        need(np.isfinite(pred[name]).all(),'forecast');log(name)
    if store:np.savez(D/'pred.npz',**pred);save(D/'fit.json',info)
    return pred
if __name__=='__main__':
    guard97();path=valid97('grad1')
    need(not (D/'seal.json').exists(),'frozen')
    start=time.monotonic();count=[]
    def log(msg):
        sec=time.monotonic()-start;count.append(msg);i=len(count)
        line=f'{clock()} {msg} {i}/16 elapsed_s={sec:.2f} ETA_s={sec*(16-i)/i:.2f}'
        with (D/'predict.log').open('a',encoding='utf8')as fp:print(line,file=fp,flush=True)
        print(line,flush=True)
    log('start');generate97(log)
    files=[D/k for k in ('protocol.md','formula.md','pred.npz','fit.json')]+list(D.glob('*.npy'))+[path/'index.json',Path(__file__)]
    save(D/'seal.json',dict(inputs={p.resolve().relative_to(ROOT).as_posix():sha(p)for p in files},time=clock()))
    log('seal')

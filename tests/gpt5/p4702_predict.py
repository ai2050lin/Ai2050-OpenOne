"""Blind to the held-out destination. Run before its logits are computed."""
from p4702_panel import *
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-10)
def predict(tag,save=True):
    path=R/tag[0]
    if save:assert not (path/'arms.npz').exists()
    a=np.load(path/'inputs.npz');ids=a['ix'];D=center(a['D'].astype(float))
    h=N*64
    src=ids[np.isin(ids//2%4,[0,3])];m=len(src)//2
    assert len(src)==h and np.array_equal(ids,np.r_[np.arange(h),src[m:]])
    x=D[np.searchsorted(ids,src)];y=D[src[:m]^2]
    out={'source':x[m:]}
    def dot(a,b):return (a*b).sum(-1)
    xy=dot(x[:m],y);xx=dot(x[:m],x[:m])
    g=xy.sum()/xx.sum()
    f=np.tile(np.arange(32),2*N)
    frame=xy.reshape(N,32).sum(0)/xx.reshape(N,32).sum(0)
    mu=x*frame[f,None]
    out['fixed']=g*x[m:];out['frame']=mu[m:]
    def solve(K,Y):
        return K[m:,:m]@np.linalg.solve(K[:m,:m]+.15*np.eye(m),Y)
    # Surface and positional baseline, normalized; no use of held labels.
    rows=read(R/f'{tag}.json')['rows']
    ids=np.array([r['ids']for r in rows])
    tok=np.array([ids[i,r['lo']:r['hi']]for i,r in enumerate(rows)])
    flags=np.stack([src//2//b%2 for b in [16,8,4,2]],1)
    words=np.c_[tok[src],tok[src^1]]
    lex=sum((col[:,None]==col[None,:]).astype(float)for col in words.T)/4
    lex+=sum((col[:,None]==col[None,:]).astype(float)for col in flags.T)/4
    lex=lex/2
    corr=unit(x)@unit(x).T
    out['surface']=(mu[m:]+solve(lex*(1+corr)/2,y-mu[:m]))
    for k in (8,14):
        data=np.load(path/f'hs{k}.npy',mmap_mode='r')
        bank=[]
        # recipient, donor minus recipient, change at destination, donor by destination interaction
        for col in [0,1,2,3,4,5,6]:
            z=data[:,col,:]
            a=z[src];b=z[src^1]-a
            sets=[a,b] if col<3 else [a,b,z[src^2]-a,z[src^3]-z[src^2]-b]
            for v in sets:
                v=unit(v-v[:m].mean(0))
                if np.any(v):bank.append(v)
        # sum normalized Gram over full native coordinates in small chunks
        K=sum((v@v.T).astype(float)for v in bank)/len(bank)
        K=(K+K*K)/2
        out[f'blind{k}']=solve(K,y)
        J=K*(1+corr)/2
        out[f'scale{k}']=mu[m:]+x[m:]*solve(J,((xy-frame[f[:m]]*xx)/np.maximum(xx,1e-9))[:,None])
        out[f'joint{k}']=mu[m:]+solve(J,y-mu[:m])
        print(tag,k,len(bank),flush=True)
        del bank
    if save:
        np.savez(path/'pred.npz',**out)
        write(path/'forecast.json',dict(at=time.strftime('%F %T'),files={k:sha(path/k)for k in ['inputs.npz','hs8.npy','hs14.npy','pred.npz']}))
    return out
if __name__=='__main__':predict(sys.argv[1])

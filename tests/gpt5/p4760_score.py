"""Numerical outcomes. No free-text classifications are used here."""
from p4760_panel import *
def ci(y):
    y=np.asarray(y,dtype=float)
    if not len(y):return None
    y=y.reshape(len(y),-1).mean(1)
    z=np.random.default_rng(4760).choice(y,(4000,len(y))).mean(1)
    return [float(y.mean()),*np.quantile(z,[.025,.975]).tolist()]
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def geometry(k):
    d=R/k;out={}
    for l in read(d/'audit.json')['points']:
        h=np.load(d/f'h{l}.npy').astype(float)
        assert h.shape[:2]==(N*2,3)
        assert abs(h[:N,0]-h[N:,0]).max()<.003
        out[l]={}
        for loc,col in enumerate(['scene','word','end']):
            x=h[:,loc].reshape(2,N//4,2,2,-1)
            z=x[:,:,:,0]-x[:,:,:,1]
            for name,u in [('raw',z[0]),('work',z[1]),('specific',z[0]-z[1])]:
                key=col+'_'+name
                size=np.sqrt((u**2).mean(-1))
                if size.max()<1e-6:
                    out[l][key]=None;continue
                p,q=unit(u[:,0]),unit(u[:,1])
                m=p@q.T
                same=m.diagonal();other=np.roll(m,-1,axis=1).diagonal()
                out[l][key]=dict(same=ci(same),other=ci(other),gain=ci(same-other),rms=ci(size),
                    hits=int((m.argmax(1)==np.arange(len(m))).sum()),matrix=m.tolist())
    return out
def phrases(k):
    f=dict(np.load(R/k/'phrases.npz'))
    lp=f['lp'].reshape(len(A),N,2,-1).astype(float)
    n=f['mask'].reshape(N,2,-1).sum(-1)
    dot=np.take_along_axis(lp,(n-1)[None,:,:,None],axis=-1)[:,:,:,0]
    z=lp.sum(-1)
    def margin(u):return u[:,:,0]-u[:,:,1]
    return f,lp,{name:margin(w)for name,w in [('full',z),('body',z-dot),('length',z/n)]}
def measures(x,ids=test,sel=None):
    y=x[:,ids].reshape(len(A),-1,2)
    if sel is not None:y=y[:,sel]
    m,s,b,j,ck,sk,cr,wr,ww,rd,last,rep=y
    d=m-s;db=b-j
    contrasts=dict(open=d,blocked=db,comp=db-d,blockLoss=m-b,jointLoss=m-j,
        repairKV=ck-s,vsBlocked=ck-j,lateOnly=m-sk,earlyOnly=m-ck,
        lateAvg=((m-sk)+(ck-s))/2,earlyAvg=((m-ck)+(sk-s))/2,paired=m+s-ck-sk,
        repairAcross=cr-s,repairSpecific=cr-wr,vsRandom=rd-s,vsWrongWord=ww-s,vsEnd=last-s)
    np.testing.assert_allclose(contrasts['earlyAvg']+contrasts['lateAvg'],d,atol=1e-8)
    base=m>0
    arm={a:dict(m=ci(z),win=int((z>0).sum()),lost=int((base&(z<=0)).sum()),restored=int((base&(s<=0)&(z>0)).sum()),harmed=int((base&(s>0)&(z<=0)).sum())) for a,z in zip(A,y)}
    return dict(n=int(m.size),eligible=int(base.sum()),arms=arm,ci={a:ci(z) for a,z in contrasts.items()})
def trace(k):
    z=np.load(R/k/'trace.npz');d=z['rms'].astype(float)
    assert np.isfinite(d).all() and np.isfinite(z['kv']).all()
    assert np.max(d[:7,[2,5]])<.00001
    np.testing.assert_allclose(d[:7,1],d[:7,3],atol=1e-5)
    np.testing.assert_allclose(d[:7,1],d[:7,4],atol=1e-5)
    assert np.max(d[:,[2,5],:,0])<.0001
    assert d[0,1,:,1].max()==0
    return {j+8:dict(word=d[j,1,test,0].mean().item(),end=d[j,:,test,1].mean(0).tolist(),
                     kv=z['kv'][j][:,test].mean((1,2)).tolist()if j<len(z['kv'])else None)
             for j in range(len(d))}
def evaluate(k):
    f,lp,m=phrases(k)
    assert lp.shape[:3]==(len(A),N,2) and np.isfinite(lp).all()
    good=(m['full'][0]>0).reshape(-1,4).all(1)
    out={n:measures(x)for n,x in m.items()}
    out.update(alternate=measures(m['full'],test-2),fourPositive=measures(m['full'],test,good),
               geometry=geometry(k),trace=trace(k))
    a=out['full'];q=a['ci']
    out['gates']=dict(compensation=q['comp'][1]>0 and q['blocked'][1]>0,transmission=q['comp'][2]<0 and q['open'][1]>0,
        restore=all(q[r][1]>0 for r in ['open','repairAcross','repairSpecific']),
        reuse=out['geometry'][8]['word_specific']['gain'][1]>0)
    write(R/f'{k}_scores.json',out)
    print(k,a['eligible'],out['gates'],{n:q[n]for n in ['open','blocked','comp','repairKV','repairAcross','repairSpecific']})
    return out
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:evaluate(k)

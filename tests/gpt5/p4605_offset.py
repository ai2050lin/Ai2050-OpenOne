"""Cross-fitted shared wording offsets. Conditional on known templates, exploratory."""
from p4605_base import *
def offsets():
    # Reuse the exact held-family predictor, substituting only the summarizer.
    # Input to summarize: original wording (24 families), then guide (24 + 8).
    acc=defaultdict(list)
    def summarize(gold,yhat,ix):
        names=np.unique(ix)
        label=np.searchsorted(names,ix)
        need(len(names)==224 and np.array_equal(names[96:],np.arange(328,456)),'identity')
        den=np.bincount(label)
        def pool(a):return np.add.reduceat(a,np.r_[0,den.cumsum()[:-1]],axis=0)/den[:,None]
        Z,H=pool(gold),pool(yhat)
        w=np.zeros((224,224))
        for j in range(len(w)):
            choice=np.arange(0,96) if j<96 else np.arange(96,192)
            choice=choice[(choice%2==j%2)&(choice//4!=j//4)]
            w[j,choice]=1/len(choice)
        mu=w@Z;off=w@(Z-H)
        loss=lambda r:np.bincount(label,np.mean(r**2,axis=1))/den
        pair=lambda x:x[::4]-x[2::4]
        diff=lambda x:np.stack([pair(x),pair(x[1:])],1).reshape(-1,x.shape[-1])
        def ag(y,sh):
            return [y[:96//sh].mean(),y[96//sh:192//sh].mean(),y[192//sh:].mean()]
        rows=[ag(loss(x),1)for x in (gold,gold-yhat,gold-mu[label],gold-yhat-off[label])]
        rows+=[ag((diff(x)**2).mean(-1),2)for x in (Z,Z-H)]
        return np.array(rows)
    # Only plain data from the two saved passes, no source evaluation.
    doc=get64()[0];sel=ids5()[0];sd=ok5('share1');tr=ok5('train1');te=ok5('test1')
    rows=np.load(sd/'ix.npz')['route'];seq=[doc['rows'][i]for i in rows]
    mask=np.array([[r['start']<=j<r['end']for j in range(33)]for r in seq])
    oi,token=np.where(mask)
    F=np.array([r['end']-1 for r in seq]);P0=np.array([len(r['ids'])-1 for r in seq])
    X=np.load(sd/'x8.npy',mmap_mode='r')
    def g(x):
        norm=lambda z:z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-10)
        u=np.arange(328);v=oi<328;r=oi[v]
        a=np.concatenate([norm((mask[:328,None].astype('f')@x)[:,0]),norm(x[u,F[u]]),norm(x[u,P0[u]])],1)
        b=norm(x[r,token[v]])
        return a@a.T,(a@a.T)[np.ix_(r,r)]+b@b.T
    A=g(X[0,:328]);B=g(X[1,:328]-X[0,:328])
    fam=np.array([doc['pairs'][i//16]['family'] for i in rows])
    for mode,ii in enumerate((np.arange(len(rows)),oi)):
        ix=ii[ii<328];chosen=np.flatnonzero(np.isin(ix//4,sel[:24]))
        H=np.zeros((len(chosen),len(ix)),'f')
        mat=A[mode]+B[mode]
        for f in np.unique(fam[ix]):
            for r in [0,1]:
                a=np.flatnonzero((fam[ix]!=f)&(ix%2==r));b=np.flatnonzero((fam[ix[chosen]]==f)&(ix[chosen]%2==r))
                T=mat[np.ix_(a,a)].astype(float);C=mat[np.ix_(chosen[b],a)].astype(float)
                C-=T.mean(0);C-=C.mean(1,keepdims=True)
                T-=T.mean(0);T-=T.mean(1,keepdims=True)
                H[np.ix_(b,a)]=np.linalg.solve(T+np.eye(len(a)),C.T).T+1/len(a)
        for l in range(26,32):
            train=np.load(tr/f'{l}.npz');test=np.load(te/f'{l}.npz');pred=np.load(U/f'pred{l}.npz')
            for k in ('KV'if mode else 'QMY'):
                vv=train[k];obs=np.concatenate([vv[chosen],test[k]])
                yh=np.concatenate([H@vv,pred[k+'hs8']])
                acc[k].append(summarize(obs,yh,np.r_[ix[chosen],ii[ii>=328]]))
    report={}
    diag=jsonread(U/'diagnostic.json')
    for k,m in acc.items():
        z,y,w,c,d,h=np.sum(m,0)
        need(abs(1-y/z-np.array(diag[k]['gain'])).max()<1e-5,'replication')
        vals=dict(meanGain=1-w/z,calibGain=1-c/z,vsMean=1-c/w,contrastGain=1-h/d,rawVsMean=1-y/w)
        report[k]={key:a.tolist() for key,a in vals.items()}
        print(k,{key:a.round(4)for key,a in vals.items()})
    save(U/'offset.json',report)
if __name__=='__main__':offsets()

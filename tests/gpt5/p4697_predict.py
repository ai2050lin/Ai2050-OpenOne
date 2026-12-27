"""All predictions locked at hs14. V effects from old panels only."""
from p4697_panel import *
from p4696_predict import training,forecast as legacy,split,center,unit,features,gram,margins
def components(z):
    ij=np.array([(a,b) for a in range(4)for b in range(4)if a!=b])
    X=np.c_[np.ones(12),np.eye(4)[ij[:,0]]-.25,np.eye(4)[ij[:,1]]-.25]
    vals=np.linalg.pinv(X)@z.reshape(-1,12,11)
    m=vals[:,:1].repeat(4,1).reshape(-1,11)
    r=vals[:,1:5].reshape(-1,11)
    d=vals[:,5:].reshape(-1,11)
    assert np.allclose((X@vals).reshape(-1,11),z-split(z))
    return m,r,d
def means(x):
    return x.reshape(-1,4,x.shape[1]).mean(1).repeat(4,0)
def panel(tag):
    return (history/'aligned' if tag=='llama' else history)/tag[0]
def byprompt(x):
    labels=np.arange(len(x))//4%2
    chunks=[features(x[labels==j]) for j in (0,1)]
    return np.stack([v.reshape(-1,4,v.shape[-1])for v in chunks],1).reshape(len(x),-1).astype(np.float32)
def fit(tag,out,doc):
    # This also creates the P4696 additive and fixed interaction comparator.
    legacy(tag,out,doc)
    p=dict(np.load(out/'forecast.npz'))
    dirs=[training(tag)[0],panel(tag)]
    targets=[];offsets=[]
    for f in dirs:
        a=np.load(f/'arms.npz')
        nat=center(a['base'])
        m,r,d=components(center(a['dynamic']))
        # common level + separately fitted item-specific roles.
        y=np.c_[nat,m,r,d]
        ids=np.arange(len(y))//4%2
        mu=np.array([y[ids==j].mean(0)for j in (0,1)])
        targets.append(y-mu[ids]);offsets.extend(mu)
    y=np.vstack(targets)
    i,j=np.array(doc['edges']).T
    labels=i//4%2
    qid=np.arange(len(doc['rows']))//4%2
    ans={}
    def predict(k,w,mu,lab):
        est=mu[qid]+w@np.linalg.solve(k+.4*np.eye(len(k)),y)
        base,m,r,d=np.split(est,4,axis=1)
        m=means(m);r=r-means(r);d=d-means(d)
        for name,v in zip(['natural','M','R','D'],[base,m,r,d]):ans[lab+name]=v
        ans[lab+'add']=m[i]+r[i]+d[j]
    for level in (0,4,8,14):
        blocks=[np.load(dr/f'f{level}.npy',mmap_mode='r')for dr in dirs+[out]]
        x=np.vstack([byprompt(b) for b in blocks[:2]])
        q=byprompt(blocks[2])
        k,w=[gram(arr,x).astype(float)for arr in [x,q]]
        mu=np.tile(np.mean(offsets,0),(2,1))
        predict(k,w,mu,'h'+str(level))
        if level==8:k8,w8=k,w
        if level==14:
            # Four old prompt centroids. Only natural unlabelled activations of the new cohort.
            a=np.stack([b[np.arange(len(b))//4%2==n,2:].mean(0,dtype=float)for b in blocks for n in (0,1)])
            u=unit(unit(a-a[:4].mean(0)).reshape(6,-1))
            coeff=u[4:]@u[:4].T@np.linalg.inv(u[:4]@u[:4].T+.4*np.eye(4))
            guess=mu+coeff@(np.asarray(offsets)-mu[0])
            predict(.7*k+.3*k8,.7*w+.3*w8,mu,'plain')
            predict(.7*k+.3*k8,.7*w+.3*w8,guess,'')
            write(out/'offsets.json',dict(coeff=coeff.tolist(),known=np.array(offsets).tolist(),estimate=guess.tolist()))
        del x,q
    ans['joint']=ans['add']+p['interaction']
    ans['plainJoint']=ans['plainadd']+p['interaction']
    ans['donor']=ans['natural'][j]
    ans['oldAdd']=p['add']
    ans['oldJoint']=p['joint']
    ans['oldNatural']=p['natural']
    ans['prior']=np.tile(np.mean(offsets,0)[:11],(len(qid),1))
    assert np.allclose(split(ans['joint']),p['interaction'])
    assert all(np.isfinite(v).all()for v in ans.values())
    np.savez(out/'blind.npz',**ans,**{key+'_55':margins(v)for key,v in ans.items()})
    write(out/'sealed.json',dict(time=time.strftime('%F %T'),hashes={p.name:sha(p)for p in out.iterdir()if p.suffix in ('.npz','.npy','.json')}))

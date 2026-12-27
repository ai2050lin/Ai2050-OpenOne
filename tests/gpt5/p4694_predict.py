"""Lock before B14. Train color-equivariant terms from leave-one-quartet-out natural predictions."""
from p4693_predict import center,unit,features,gram,margins,levels,estimate
from p4694_panel import *
from itertools import combinations
def cells(n):
    pairs=[(i,j) for i in range(4)for j in range(4)if i!=j]
    ix=[]
    for i,j in combinations(range(4),2):
        other=[k for k in range(4)if k not in [i,j]]
        ix.append([pairs.index((a,b))for a in [i,j]for b in other])
    return (np.arange(n)[:,None,None]*12+np.array(ix)).reshape(-1,4)
def contrast(v,idx):
    a,b,c,d=idx.T
    return (v[a]-v[b])-(v[c]-v[d])
def split(v):
    i,j=np.where(~np.eye(4,dtype=bool))
    X=np.c_[np.eye(4)[i],np.eye(4)[j]]
    return ((np.eye(12)-X@np.linalg.pinv(X))@v.reshape(-1,12,v.shape[1])).reshape(v.shape)
def basis(a,b):
    # Same coefficients for every color. Interaction term is the only non-additive predictor.
    oa,ob=[np.exp(x-x.max(1,keepdims=True))for x in (a,b)]
    pa,pb=[x/x.sum(1,keepdims=True)for x in (oa,ob)]
    def stack(v):return np.stack([center(x) for x in v],2)
    return stack([a,b,pa,pb,a*a,b*b]),stack([a*b,pa*pb,a*pb,b*pa,a*b*b,b*a*a])
def ridge(x,y,alpha):
    x=x.reshape(-1,x.shape[-1])
    y=y.reshape(-1)
    return np.linalg.solve(x.T@x+alpha*np.eye(x.shape[-1]),x.T@y)
def forecast(tag,out,doc):
    assert not (out/'arms.npz').exists()
    prev=read(train/f'{tag}.json')
    folder=train/tag[0]
    arms=np.load(folder/'arms.npz')
    y=center(arms['base'])
    z=center(arms['dynamic'])
    a,b=np.array(prev['edges']).T
    i,j=np.array(doc['edges']).T
    data={}
    def load(d,l):
        v=np.load(d/f'f{l}.npy')
        f=v.reshape(-1,2,4,6,v.shape[-1])
        h=[features(f[:,pos].reshape(-1,6,v.shape[-1])) for pos in range(2)]
        return np.stack([a.reshape(len(f),4,-1)for a in h],1).reshape(len(v),-1)
    for l in levels:
        x,q=load(folder,l),load(out,l)
        k=gram(x,x)
        w=gram(q,x)
        data[f'h{l}']=estimate(k,w,y)
    # Exact blocked leave-out ridge including refitting the intercept.
    n=len(y)
    inv=np.linalg.inv(k+.4*np.eye(n))
    g=inv.sum(1)
    L=inv-np.outer(g,g)/g.sum()
    beta=L@y
    loo=np.vstack([y[r:r+8]-np.linalg.solve(L[r:r+8,r:r+8],beta[r:r+8])for r in range(0,n,8)])
    data['natural']=w@beta+(g@y/g.sum())
    data['mean']=np.broadcast_to(y.mean(0),data['natural'].shape)
    data['donor']=data['natural'][j]
    main,cross=basis(loo[a],loo[b])
    newmain,newcross=basis(data['natural'][i],data['donor'])
    var=np.sqrt(np.mean(split(cross.reshape(-1,11*6)).reshape(cross.shape)**2,(0,1))).clip(1e-7)
    v=split(cross.reshape(-1,66)).reshape(cross.shape)/var
    # The pure training target is the part orthogonal to both identities.
    coef=ridge(v,split(z),.05*v.shape[0]*11)
    pred=split((newcross/var)@coef)
    addcoef=ridge(main,z,10.)
    data['add']=newmain@addcoef
    data['joint']=data['add']+pred
    data['interaction']=pred
    data['epsilon']=data['joint']-data['donor']
    # Secondary difference-of-embeddings predictor for pure interactions using a projected product kernel.
    idx=cells(n//4)
    u,vv=a[idx[:,0]],a[idx[:,2]]
    r,d=b[idx[:,0]],b[idx[:,1]]
    ix=cells(len(doc['rows'])//4)
    def mat(G,ii,jj,cc):
        def diff(fr,to,l,h):
            return G[np.ix_(fr,l)]-G[np.ix_(fr,h)]-G[np.ix_(to,l)]+G[np.ix_(to,h)]
        return diff(ii[cc[:,0]],ii[cc[:,2]],u,vv)*diff(jj[cc[:,0]],jj[cc[:,1]],r,d)
    K=mat(k,a,b,idx)
    target=contrast(z,idx)
    alternative=mat(w,i,j,ix)@np.linalg.solve(K+2*np.eye(len(idx)),target)
    data['four']=contrast(data['joint'],ix)
    data['kernel']=alternative
    assert all(np.isfinite(v).all()for v in data.values())
    f=out/'forecast.npz'
    assert not f.exists()
    np.savez(f,**data,**{k+'_55':margins(v)for k,v in data.items()})
    write(out/'lock.json',dict(time=time.strftime('%F %T'),digest=sha(f),source=sha(train/'final.json'),code=sha(Path(__file__)),
       weights=[addcoef.tolist(),coef.tolist(),var.tolist()],features={l:sha(out/f'f{l}.npy')for l in levels}))

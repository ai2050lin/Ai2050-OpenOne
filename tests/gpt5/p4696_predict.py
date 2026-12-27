from p4694_predict import *
from p4696_panel import B,prev
doses=[-1.,-.5,-.25,-.125,-.0625,0.,.0625,.125,.25,.5,1.]
llama=ROOT/'models/hf/Llama-3.1-8B'
def training(tag):
    if tag=='llama':return B/'lt',read(B/'lt.json'),B/'lt/done.json'
    return prev/tag[0],read(prev/f'{tag}.json'),prev/'final.json'
def forecast(tag,out,doc):
    assert not (out/'arms.npz').exists()
    folder,prev,source=training(tag)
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
    data['legacy']=data['joint']
    # Freeze P4694's consistent dual-difference estimator as the primary candidate.
    L=contrast(np.eye(12),cells(1))
    item=(np.linalg.pinv(L)@alternative.reshape(-1,6,11)).reshape(-1,11)
    assert np.allclose(contrast(item,ix),alternative)
    data['interaction']=item
    data['joint']=data['add']+item
    data['epsilon']=data['joint']-data['donor']
    data['four']=alternative
    assert all(np.isfinite(v).all()for v in data.values())
    f=out/'forecast.npz'
    assert not f.exists()
    np.savez(f,**data,**{k+'_55':margins(v)for k,v in data.items()})
    write(out/'lock.json',dict(time=time.strftime('%F %T'),digest=sha(f),source=sha(source),code=sha(Path(__file__)),
       weights=[addcoef.tolist(),coef.tolist(),var.tolist()],features={l:sha(out/f'f{l}.npy')for l in levels}))

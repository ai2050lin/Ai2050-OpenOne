from p4645_base import *
def fit45(names,features,idx,pairs,tr,fit):
    # Names are observable. IDs address identical rows only. Training C outcomes only.
    n=len(names);a,b=pairs.T;trows=np.unique(a[tr])
    assert np.array_equal(np.arange(len(idx)),idx)
    y=fit.astype(float);y-=y.mean(-1,keepdims=True)
    val=y[:,:8].copy();val[:,1:]-=val[:,:1]
    _,occ=np.unique(a[tr],return_index=True)
    centre=val[occ,0];delta=val[:,1:].reshape(len(tr),-1)
    ans={}
    def solve(k,h,labels):
        v=h.mean(0);d=h-v;d-=d.mean(1,keepdims=True)
        w=k-v;w-=w.mean(1,keepdims=True)
        mu=labels.mean(0)
        return mu+w@np.linalg.solve(d+.1*np.eye(len(h)),labels-mu)
    r=np.searchsorted(trows,a[tr]);u=np.searchsorted(trows,b[tr])
    def fitkernel(name,K):
        base=solve(K,K[trows],centre)
        def kin(i,j):
            x=K[i][:,r];y=K[j][:,u]
            return (x+y+x*y)/3
        z=kin(a,b)
        dv=solve(z,z[tr],delta).reshape(len(a),7,11)
        ans[name]=np.concatenate([base[a,None],dv],axis=1)
    ans['constant']=np.zeros((len(a),8,11));ans['constant'][:,0]=centre.mean(0)
    vec=TfidfVectorizer(analyzer='char',ngram_range=(2,4),lowercase=False,use_idf=False,dtype=np.float64)
    char=vec.fit_transform([names[i]for i in trows])
    fitkernel('char',(vec.transform(names)@char.T).toarray())
    def gram(x):
        v=t.nn.functional.normalize(x.float(),dim=1);c=v@v[trows].T
        return ((c+c.square())*.5).cpu().numpy().astype(float)
    joint=0
    for key,z in features.items():
        k=sum(gram(v)for v in z)/len(z)
        fitkernel(key,k);joint+=k/len(features)
    fitkernel('joint',joint)
    np.savez(s.out/'predictions.npz',**ans)
    write(s.out/'lock.json',dict(time=time.time(),hash=sha(s.out/'predictions.npz'),fit=sha(s.out/'fit.npy'),index=sha(s.out/'index.npz')))


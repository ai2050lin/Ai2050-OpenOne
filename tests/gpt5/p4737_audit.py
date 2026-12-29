"""Offline independent forecast and response checks plus exploratory depth readbacks."""
from p4737_forecast import *
def audit(tag):
    d=R/tag;F=np.load(d/'forecast.npz');X=np.load(old36/tag/'forecast.npz');a=read(d/'arms.json');m=read(d/'meta.json')
    q=np.load(d/'map.npz');z=q['z'].astype(float);j=m['unit'];W=q['W'].astype(float)
    L=np.load(d/'scores.npz')['logits'].astype(float);ch=read(R/f'{tag}_results.json')
    Y,_=train(tag);errors={}
    def check(name,v):errors[name]=float(np.max(abs(v)))
    rows=read(R/f'{tag}.json')['rows']
    assert not {r['name'].casefold() for r in rows[:576]}&{r['name'].casefold() for r in read(old36/f'{tag}.json')['rows']}
    assert all(len(set(r['N'])&set(r['R']))==0 for r in rows)
    for level in ['0','8','14']:
        ix=np.arange(0,576,21)
        T=np.concatenate([X['hs'+level][:,:960],F['hs'+level][:,ix]],1).astype(float)
        T-=T[:,:960].mean(1,keepdims=True)
        T/=np.maximum(1e-12,np.sqrt((T*T).sum(-1,keepdims=True)))
        n,r,l=T@T[:,:960].transpose(0,2,1)
        K=((1+n)*(1+r)+l-1)/4
        weights=np.linalg.solve(K[:960]+np.eye(960)*.5,K[960:].T).T
        check('prediction'+level,Y.mean(0)+weights@(Y-Y.mean(0))-F['p'+level][ix])
    check('predDose',F['safe']-F['raw']*F['keep']*F['shrink'][np.searchsorted(F['quantiles'],F['p14'][:,24])])
    assert F['keep'][:576].reshape(-1,2).sum(0).tolist()==[216,216]
    for l in ['P','S','PR','safe']:
        diff=(L[a.index(l)]-L[0])[:576]
        exact=((diff[:,:,None]-diff[:,None,:])**2).sum()/(22*576)
        check('E'+l,exact-ch['sets']['all']['arms'][l]['E'])
    late=np.load(d/'late.npz')['W'].astype(float)
    ids=[v for v in range(32)if v!=j];I=a.index('PR')
    detail={}
    def norm(x):return np.sqrt((x*x).sum(-1))
    for i,(k,index) in enumerate(zip(['T','G','TG','C'],[[j],ids,list(range(32)),[v+32 for v in ids]])):
        dx=(z[1]-z[I])[:576,index]@W[:,index].T
        change=late[:,i+1,:576]-late[:,0,:576]
        projection=(change*dx).sum((1,2))/(dx*dx).sum()
        ac=center(L[a.index('PR_'+k)]-L[I])[:576]
        cl=center(L[a.index('late_PR_'+k)]-L[I])[:576]
        resp=ac-cl
        detail[k]=dict(index=q['idx'][index].tolist(),rms=float(np.sqrt(np.mean(norm(dx)**2))),
            byBlock=projection.tolist(),netAlign=float(projection.sum()),
            opposite=int(((resp*cl).sum(-1)<0).sum()),vsFrozen=float((resp*cl).sum()/(cl*cl).sum()),
            indirect=float((resp*resp).sum()/(cl*cl).sum()))
        check(k,(-2*(resp*cl).sum()-(resp*resp).sum())/576-ch['sets']['all']['group'][k]['net'])
    assert max(errors.values())<.00001,errors
    write(R/f'{tag}_audit.json',dict(error=errors,group=detail))
    print(tag,max(errors.values()),'group',detail['G'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)

from p4638_capture import *
from p4637_predict import dev,step,grams,setup,inputs37,apply
def nearest(rr,tr,f):
    k=grams(rr,tr,f)['x14'][:,tr]
    n=np.array([o['n']for o in rr]);fam=np.array([o['group']for o in rr])
    k-=.12*np.abs(n[:,None]-n[tr][None,:])
    k[fam[:,None]==fam[tr][None,:]]=-np.inf
    ids=np.argsort(-k,axis=1)[:,:12]
    weights=np.exp(np.take_along_axis(k,ids,axis=1)/.08)
    return ids,weights/weights.sum(1,keepdims=True)
def covariances(A,D0,V,idx,w,n,p,d,u):
    count=len(idx);a=len(idx[0])
    def relative(source,mask):
        sample=source[idx]
        avg=t.bmm(w[:,None],sample.flatten(2)).reshape(count,1,*source.shape[1:])
        return ((sample-avg)*mask[:,None]).flatten(0,1)
    q,vg=positions(n);vm=vg[:,:11]
    pp=relative(A,(vg[:,:,None]&vm[:,None,:])[:,:,None,:])
    dd=relative(D0,vg[:,None,:,None,None]);vv=relative(V,vm[:,:,None])
    def rep(x):return x.repeat_interleave(a,dim=0)
    def term(g,v):
        v=t.einsum('ncth,nth->nc',g,v).view(count,a,10)
        return expand(-.75*(w[:,:,None]*v).sum(1).cpu().numpy().astype('d'))
    m=rebuild(pp,dd)
    return np.stack([term(m,rep(u)),term(rebuild(pp,rep(d)),vv),term(rebuild(rep(p),dd),vv),term(m,vv)],1)
def fit_cal(X,y,tr,weight=None):
    # regress centered 11-way responses, single slopes and a calibrated intercept per color
    if weight is None:weight=np.ones(len(tr))
    wt=weight/weight.sum()
    assert len(y)==len(tr)==len(wt)
    xm=np.einsum('n,nci->ci',wt,X[tr]);ym=wt@y
    x=X[tr]-xm;z=y-ym
    A=np.einsum('n,nci,ncj->ij',wt,x,x)
    B=np.einsum('n,nci,nc->i',wt,x,z)
    coeff=np.linalg.solve(A+np.eye(len(A))*(.1/len(tr)),B)
    return (X-xm)@coeff+ym,coeff.tolist()
@t.no_grad()
def run(doc):
    assert not (L/'lock.json').exists() and not (L/'test1').exists()
    rr=doc['rows'];N=len(rr);tr=np.array(chosen(rr,True));ts=np.array(chosen(rr,False))
    fit=valid('fit1');early=valid('early1');feat=np.load(early/'feat.npz')
    assert tr.tolist()==read(fit/'audit.json')['ix']
    n=np.array([o['n']for o in rr]);fam=np.array([o['group']for o in rr])
    W=setup(rr,tr,feat);z=feat['x14'][:,2];K=kernel(z-z[tr].mean(0))
    W['tail']=operator(K,tr)
    for g in sorted(set(fam[tr])):
        v=fam[tr]!=g;W['tail'][tr[~v]]=0
        W['tail'][np.ix_(tr[~v],np.where(v)[0])]=operator(K,tr[v])[tr[~v]]
    for a in W.values():
        assert abs(a[fam[:,None]==fam[tr][None,:]]).max()<1e-6
    y,post=np.load(fit/'y.npy').astype('d');dy=center(post-y)
    b={k:w@center(y)for k,w in W.items()};e={k:w@dy for k,w in W.items()}
    win=y.argmax(-1);cnt=np.bincount(win,minlength=11);gap=np.diff(np.sort(y)[:,-2:],axis=1).ravel()
    weight=1/(np.sqrt(cnt[win])*(.5+gap))
    features=['char','x0','x8','x14','name','tail']
    x=np.stack([b[k]for k in features],-1)
    b['joint'],beta=fit_cal(x,center(y),tr,weight)
    b['neutral'],beta0=fit_cal(x,center(y),tr)
    ids,w=nearest(rr,tr,feat)
    assert not np.any(fam[:,None]==fam[tr[ids]])
    np.savez(L/'weights.npz',neighbours=ids,prob=w,**W)
    A,D0,V=inputs37(fit);proxy=dev(np.load(early/'proxy14.npy'));pt=proxy[tr]
    scores=[];moments=[]
    for i in range(0,N,12):
        r=slice(i,i+12);nn=dev(n[r]).long()
        p,d,u=step(dev(W['x14'][r]),A,D0,V,proxy[r],pt,nn)
        scores.append(deriv(rebuild(p,d).cpu().numpy(),u.cpu().numpy()))
        moments.append(covariances(A,D0,V,t.as_tensor(ids[r],device='cuda'),dev(w[r]),nn,p,d,u))
        if i%120==0:s.log('joint '+str(i),10+int(i/N*80))
    m=np.concatenate(moments);e['product']=np.concatenate(scores)
    e['raw2']=e['product']+m[:,:3].sum(1);e['raw3']=e['raw2']+m[:,3]
    coeff={}
    for key,j in [('independent',0),('second',3),('third',4)]:
        x=np.concatenate([e['product'][:,:,None],m[:,:j].transpose(0,2,1)],axis=-1)
        e[key],coeff[key]=fit_cal(x,dy,tr)
    for name,obj in [('base',b),('effect',e)]:
        assert all(np.isfinite(x).all()for x in obj.values())
        np.savez(L/(name+'.npz'),**obj)
    np.save(L/'terms.npy',m)
    paths=[L/'seal.json',L/'design.json',L/'forecast.md',early/'done.json',fit/'done.json',L/'base.npz',L/'effect.npz',L/'terms.npy',L/'weights.npz',*L.parent.parent.glob('p4638*.py')]
    write(L/'lock.json',dict(tr=tr.tolist(),ts=ts.tolist(),features=features,beta=beta,neutral=beta0,coeff=coeff,training=cnt.tolist(),files={p.relative_to(ROOT).as_posix():sha(p)for p in paths},time=time.strftime('%F %T')))
if __name__=='__main__':launch(run)

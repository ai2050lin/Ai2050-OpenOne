from p4637_capture import *
def dev(x):return t.as_tensor(x,device='cuda',dtype=t.float32)
def apply(w,x):return (w@x.flatten(1)).view(len(w),*x.shape[1:])
def step(w,A,T,V,proxy,pt,n):
    ok=t.arange(11,device='cuda')<n[:,None]
    q,v=positions(n)
    visible=(q[:,:,None]>=q[:,None,:11])&v[:,:,None]&ok[:,None]
    p=apply(w,A).clamp_min_(0)*visible[:,:,None,:]
    p/=p.sum(-1,keepdim=True).clamp_min(1.)
    d=apply(w,T)*v[:,None,:,None,None]
    u=(proxy+apply(w,V-pt))*ok[:,:,None]
    return p,d,u
def grams(rr,tr,feat):
    char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name']for o in rr]).toarray()
    K={'char':kernel(char),'name':kernel(feat['x14'][:,:2])}
    for key in feat.files:
        x=feat[key]
        parts=[kernel(x[:,0]),kernel(x[:,1])]
        if key!='x0':parts.append(kernel(x[:,2]-x[tr,2].mean(0)))
        K[key]=np.mean(parts,axis=0)
    return K
def setup(rr,tr,f):
    idx=np.arange(len(rr));fam=np.array([o['group']for o in rr]);n=np.array([o['n'] for o in rr])
    W={}
    for k,a in grams(rr,tr,f).items():
        w=operator(a,tr)
        for g in sorted(set(fam[tr])):
            v=fam[tr]!=g;w[tr[~v]]=0
            w[np.ix_(tr[~v],np.where(v)[0])]=operator(a,tr[v])[tr[~v]]
        W[k]=w
    w=np.asarray(fam[:,None]!=fam[tr][None,:],dtype=float)
    W['mean']=w/w.sum(1,keepdims=True)
    v=w*(n[:,None]==n[tr][None,:])
    W['length']=np.where(v.sum(1,keepdims=True)>=4,v/v.sum(1,keepdims=True).clip(1),W['mean'])
    return W
def inputs37(fit):
    return [dev(np.load(fit/k,mmap_mode='c')) for k in ['P.npy','D.npy','V.npy']]
@t.no_grad()
def run(doc):
    assert not (I/'lock.json').exists() and not (I/'test1').exists()
    fit=valid('fit1');early=valid('early1');rr=doc['rows'];N=len(rr)
    tr=np.array(chosen(rr,True));ts=np.array(chosen(rr,False))
    assert tr.tolist()==read(fit/'audit.json')['ix']
    n=np.array([o['n']for o in rr]);W=setup(rr,tr,np.load(early/'feat.npz'))
    np.savez(I/'weights.npz',**W)
    y,z=np.load(fit/'y.npy').astype('d');dy=center(z-y)
    base={k:w@center(y)for k,w in W.items()}
    effect={k:w@dy for k,w in W.items()}
    A,T,V=inputs37(fit)
    G=dev(gradname(np.load(fit/'grad.npy',mmap_mode='r'),n[tr]))
    for ix,key in enumerate(['mean','length','x0','x8','x14']):
        w=dev(W[key]);proxy=dev(np.load(early/('proxy'+key[1:]+'.npy'))) if key[0]=='x'else t.zeros(N,11,1024,device='cuda')
        g=[];v=[];direct=[]
        for i in range(0,N,56):
            r=slice(i,i+56)
            mask=t.arange(11,device='cuda')<dev(n[r])[:,None]
            p,d,u=step(w[r],A,T,V,proxy[r],proxy[tr],dev(n[r]).long())
            g.append(rebuild(p,d).cpu().numpy());v.append(u.cpu().numpy())
            direct.append((apply(w[r],G)*mask[:,None,:,None]).cpu().numpy())
        g=np.concatenate(g);v=np.concatenate(v);direct=np.concatenate(direct)
        effect['PDV_'+key]=deriv(g,v);effect['GV_'+key]=deriv(direct,v)
        if key=='x14':
            np.save(I/'ghat.npy',g);np.save(I/'vhat.npy',v)
        del g,direct
        s.log('predict '+key,10+17*ix)
    cal=[];beta=[]
    for c in COL:
        a,b=effect['PDV_x14'],effect['x14']
        X=np.stack([np.ones(N),a[:,c]-a[:,9],b[:,c]-b[:,9]],1)
        coef=np.linalg.solve(X[tr].T@X[tr]+np.diag([0,.1,.1]),X[tr].T@(dy[:,c]-dy[:,9]))
        cal.append(X@coef);beta.append(coef.tolist())
    effect['cal']=expand(np.stack(cal,1))
    for k,b in [('base',base),('effect',effect)]:
        assert all(np.isfinite(o).all()for o in b.values())
        np.savez(I/(k+'.npz'),**b)
    paths=[early/'done.json',fit/'done.json',I/'forecast.md',I/'seal.json',I/'design.json',I/'weights.npz',I/'ghat.npy',I/'vhat.npy',I/'base.npz',I/'effect.npz',*I.parent.parent.glob('p4637*.py')]
    write(I/'lock.json',dict(tr=tr.tolist(),ts=ts.tolist(),beta=beta,files={p.relative_to(ROOT).as_posix():sha(p)for p in paths},time=time.strftime('%F %T')))
if __name__=='__main__':launch(run)

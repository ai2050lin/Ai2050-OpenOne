"""Leave full families out of all early predictors. Estimate the effects of known teaching updates."""
from p4603_base import *
midx=np.array([0,1,2,3,4,5,6,7])
swap=midx.reshape(2,4)[::-1].ravel()
def steps(K,norm):
    out=np.zeros((3,len(K),2,8));pre=np.empty((3,len(K),2,16))
    for i,h in enumerate(K):
        for j,pj in enumerate(perm):
            for a,more in enumerate([[],[3],[9]]):
                ii=pj[[0,*more,6,7,2,8]]
                w=h[np.ix_(ii,ii)];w=(w+w.T)/2
                r=np.linalg.solve(w+1e-6*np.diag(w.diagonal()),[1.]*(1+len(more))+[0.]*4)
                r*=norm[i,j]/np.sqrt(r@w@r)
                out[a,i,j,[use.index(k)for k in ii]]=r
                pre[a,i,j]=h[pj][:,ii]@r
    need(np.isfinite(out).all(),'coef')
    return out,pre
def design(doc):
    ft=features(doc,G)
    x=np.load(G/'h19.npy',mmap_mode='r')
    for name,what in [('h19name',0),('h19',1)]:
        v=[]
        for i,r in enumerate(doc['rows']):
            if i%16 in [0,3,6,9]:
                v.append(x[i,len(r['ids'])-1]if what else x[i,r['start']:r['end']].mean(0))
        a=np.array(v,float).reshape(-1,4,5120);a/=np.linalg.norm(a,axis=-1,keepdims=True)
        a=np.stack([a,a[:,[2,3,0,1]]],1).reshape(-1,4,5120)
        ft[name]=(a@a.transpose(0,2,1))[:,*np.triu_indices(4,1)]
    ft['h19']=np.c_[ft.pop('h19name'),ft['h19']]
    return ft
def smoother(fam,X):
    H=np.zeros((len(X),len(X)))
    for f in sorted(set(fam)):
        tr=(fam!=f)&(fam!='external');te=fam==f
        z=(X-X[tr].mean(0))/np.maximum(X[tr].std(0),1e-8)
        H[np.ix_(te,tr)]=1/tr.sum()+z[te]@np.linalg.solve(z[tr].T@z[tr]+10*np.eye(X.shape[1]),z[tr].T)
    need(np.max(abs(H.sum(1)-1))<1e-7 and not H[fam[:,None]==fam[None,:]].any(),'fold')
    return H
def J(x):return (x[...,0]-x[...,1]+x[...,2]-x[...,3])/2
def predict(tag):
    doc=parent63();d=valid63(tag);pairs=doc['pairs'];n=len(pairs)
    need(not (E/'seal.json').exists(),'sealed')
    gram=np.load(d/'grams.npz')
    K=gram['K'].astype(float)
    norm=np.load(R/'plan.npz')['norms'][8]
    coef,oracle=steps(K,norm)
    cr=coef.copy();cr[:,:,1]=cr[:,:,1,swap]
    def relative(x):
        return np.stack([x,x[:,[1,0,3,2]][:,:,swap]],1).reshape(n*2,4,8,-1).astype(float)
    A,B=[relative(gram[k])for k in ['A','D']]
    def effect(a,b):
        k=np.einsum('jrtw,jrtw->jrt',a,b).reshape(n,2,4,8)
        return np.einsum('isrt,aist->aisr',k,cr)
    ref=oracle[...,receivers]
    err=np.max(abs(effect(A,B)-ref))/abs(ref).max()
    need(err<.001,'gram')
    ps=dict(gradient=ref,zero=ref*0);FAM=np.repeat([p['family'] if p['group']==85 else 'external'for p in pairs],2)
    metrics={};folds={}
    for k,X in design(doc).items():
        H=smoother(FAM,X);folds[k]=H
        apply=lambda v:(H@v.reshape(n*2,-1)).reshape(v.shape)
        a=apply(A);b1=apply(B)
        ps[k]=effect(a,b1)
        ps[k+'_realA']=effect(A,b1);ps[k+'_realD']=effect(a,B)
        ps[k+'_direct']=np.einsum('ij,ajr->air',H,ref.reshape(3,n*2,4)).reshape(ref.shape)
        metrics[k]=np.stack([np.linalg.norm(u.reshape(n*2,-1),axis=1)for u in (a-A,b1-B,A,B)]).reshape(4,n,2)
        print(k,'done',flush=True)
    np.savez(E/'plan.npz',coef=coef,oracle=oracle,norm=norm)
    np.savez(E/'pred.npz',**ps);np.savez(E/'err.npz',**metrics);np.savez(E/'fold.npz',**folds)
    save(E/'seal.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),reconstruct=float(err),grad=sha(d/'index.json'),
        code=sha(Path(__file__)),files={s:sha(E/s)for s in ['protocol.md','pred.npz','plan.npz','fold.npz','err.npz']}))
    print('forecast',sha(E/'seal.json'))
def sealed63(tag):
    d=valid63(tag);f=jsonread(E/'seal.json');check(d/'index.json',f['grad']);check(Path(__file__),f['code'])
    for k,h in f['files'].items():check(E/k,h)
    return d
if __name__=='__main__':predict(sys.argv[-1])

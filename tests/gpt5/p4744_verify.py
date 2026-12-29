"""Independent checks using uncentered logit pairs, three updates and SVD ridge."""
from p4744_score import *
def verify(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows']
    i,j=np.triu_indices(11,1)
    def raw(path):
        return dict(zip(read(path/'arms.json'),np.load(path/'scores.npz')['logits'].astype(float)))
    def diff(x):return x[...,i]-x[...,j]
    def val(s):
        a=diff(s['free_own']-s['free_omit']);out=[]
        for k in axes:
            b=diff(s['free_'+k]-s['free_omit']);g=diff(s['g_'+k]-s['free_omit'])
            u=dot(b,g)/dot(b,b);r=g-u[:,None]*b
            out.append(np.c_[u,cos(a,g)-cos(a,b),dot(r,r)/dot(g,g),cos(a,b),norm(g)/norm(b),dot(r,a)/dot(a,a)])
        return np.stack(out,1)
    old=raw(old43/tag);s=raw(d);t=val(s);y=val(old)
    a=np.load(d/'matrix.npz');e=np.load(d/'early.npz');m=np.load(d/'match.npz')
    assert np.isfinite(np.load(d/'scores.npz')['kl']).all()
    assert all(len(x['ids'])==p+1 for x,p in zip(rows,np.load(d/'state.npz')['pos']))
    assert all(len({x['gold']for x in rows[k:k+8]})==1 for k in range(0,len(rows),8))
    chk=dict(matrix=abs(a['truth']-t).max(),early=abs(np.load(d/'state.npz')['A']-e['h14'][2]).max())
    E={k:np.mean(diff(v-s['free_own'])**2,-1)for k,v in s.items()}
    chk['err']=abs(np.stack(list(E.values()))-a['errors']).max()
    z=m['logits'].astype(float)
    chk['dual']=abs(np.concatenate([z[k].reshape(12,len(rows),11)for k in [0,3]])-np.stack(list(s.values()))).max()
    v=diff(z[:,:,1:]-z[:,:,:1]);ener=dot(v,v)/11
    target=ener[0].min((0,1))*.25
    u=m['doses'].astype(float)
    chk['dose']=abs(np.clip(u[:-1]*np.sqrt(target/ener[:-1]),.00001,1)-u[1:]).max()
    assert np.array_equal((abs(ener[-1]/target-1)<=.02).all((0,1)),a['strict'])
    p,q,r=diff(m['split'].astype(float)-z[-1,0,0])
    chk['head']=abs(p+q-r).max();chk['perp']=abs(dot(q,v[-1,0])/11).max()
    chk['parts']=abs(a['components'][0]+a['components'][1]-a['components'][2]).max()
    oldrows=read(old43/f'{tag}.json')['rows'];oe=np.load(old43/tag/'early.npz')
    for f,mask in enumerate(e['mask']):
        train={x['name'].casefold()for x,k in zip(oldrows,mask)if k}
        test={x['name'].casefold()for k,x in enumerate(rows)if k//8%4==f}
        assert not train&test
    for key in ['lex','hs0','hs8','hs14']:
        X=metadata(oldrows);Q=metadata([r for x in rows for r in (x,x)])[::2]
        if key!='lex':
            v=geom(oe['h'+key[2:]]);w=geom(e['h'+key[2:]].repeat(2,1))[::2]
            X=np.c_[X,v,v[np.arange(len(v))^8]];Q=np.c_[Q,w,w[np.arange(len(w))^4]]
        errs=[]
        for f,mask in enumerate(e['mask']):
            test=np.arange(len(Q))//8%4==f
            x=X[mask];mu=x.mean(0);sd=x.std(0);sd[sd<1e-5]=1
            l,c,r=np.linalg.svd((x-mu)/sd,full_matrices=False)
            b=y[mask].reshape(mask.sum(),-1);v=b.mean(0)
            pred=v+np.clip((Q[test]-mu)/sd,-4,4)@r.T@((c/(c*c+150))[:,None]*(l.T@(b-v)))
            errs.append(abs(pred-e[key][test].reshape(len(pred),-1)).max())
        chk[key]=max(errs)
    print(tag,chk,flush=True)
    assert max(chk.values())<.01 and max(chk[k]for k in ('matrix','early','err','lex','hs0','hs8','hs14'))<1e-6
    write(R/f'{tag}_verify.json',{k:float(v) for k,v in chk.items()})
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:verify(tag)

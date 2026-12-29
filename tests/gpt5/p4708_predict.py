"""Pre-endpoint prediction from initial tokens and hs8/14, using only P4707 responses."""
from p4708_panel import *
def rotate(n):
    i=np.arange(n)
    return i^1 if n==256 else 3*(i//3)+(i+1)%3
def kernels(x,doc,k,root):
    out={}
    for tri in [False,True]:
        a=doc['near']if tri else doc['binary'];b=doc['old']if tri else doc['dyn']
        n=len(a);left=256 if tri else 0
        ids=np.r_[np.arange(n)+544+left,np.arange(n)+left]
        im=np.array([list(range(x.shape[1]-33,x.shape[1]-31))+list(range(x.shape[1]-25,x.shape[1]-23))+list(range(x.shape[1]-17,x.shape[1]-15))if tri else [r['lo'],r['lo']+1,r['reflo'],r['reflo']+1]for r in b+a])
        import torch as t
        h=x[t.as_tensor(ids,device=x.device)]
        def gram(y):
            y=t.nn.functional.normalize(y,dim=-1).transpose(0,1)
            return (y@y.transpose(1,2)).mean(0).cpu().numpy().astype(float)
        j=t.as_tensor(np.r_[rotate(n),n+rotate(n)],device=x.device)
        z=h[:,-11:-4]
        names=h[t.arange(2*n,device=x.device)[:,None],t.as_tensor(im,device=x.device)]
        out[str(n)+'N']=gram(names)
        out[str(n)+'A']=gram(z)
        out[str(n)+'B']=gram(z[j]-z)
    np.savez(root/f'grams{k}.npz',**out)
def forecast(doc,tag,root):
    prev=prev07/tag[0]
    binary=effects(np.load(prev/'dynamic.npz'))
    z=np.load(prev/'endpoints.npz')
    mask=256+np.array([i for i,r in enumerate(read(prev07/f'{tag}.json')['three'])if r['mode']=='near'])
    base=center(z['base'][mask].astype(float))
    shift=center(z['14drop'][mask].astype(float))-base
    # Old deletion contrast is a surrogate for the new U path; no new labels.
    tri=np.column_stack((base,center(z['14whole'][mask].astype(float)),shift-shift[rotate(288)]))
    result={}
    for n,y in [(256,binary),(288,tri)]:
        rows=doc['dyn']+doc['binary']if n==256 else doc['old']+doc['near']
        ii=np.flatnonzero((np.arange(2*n)&2)==0) if n==256 else np.arange(n*2)
        labels=np.array([rows[i]['frame'if n==256 else 'slot']for i in ii])
        cnt=len(y);assert len(ii)==2*cnt
        temp=np.stack([y[labels[:cnt]==u].mean(0)for u in labels])
        result[str(n)+'template']=temp[cnt:]
        result[str(n)+'mean']=np.broadcast_to(y.mean(0),(cnt,y.shape[1]))
        for k in [0,8,14]:
            gs=np.load(root/f'grams{k}.npz')
            a,b,m=[gs[str(n)+code] for code in 'ABN']
            g=.5*a+.5*b
            if n==256:
                av=(g+g[np.arange(2*n)^2])/2
                av=(av+av[:,np.arange(2*n)^2])/2
                delta=g-g[np.arange(2*n)^2]
                delta=delta-delta[:,np.arange(2*n)^2]
                delta/=max(1.e-5,np.diag(delta)[:n].mean())
                g=av+delta
            g,m=(v[np.ix_(ii,ii)]for v in (g,m))
            def fit(gram):
                h=gram[:cnt].copy()
                h-=h[:,:cnt].mean(1,keepdims=True)
                h-=h.mean(0,keepdims=True)
                v=y-temp[:cnt]
                return temp[cnt:]+v.mean(0)+h[:,cnt:].T@np.linalg.solve(h[:,:cnt]+.05*np.eye(cnt),v-v.mean(0))
            for typ,w in [('ctx',g),('mix',(g+m)/2)]:
                kernel=w+w*w
                pred=fit(kernel)
                if n==256:
                    signs=np.array([1 if rows[i]['chosen']else -1 for i in ii])
                    odd=fit(kernel*np.outer(signs,signs))
                    odd[:,22:24]=pred[:,22:24]
                    pred=odd
                result[str(n)+typ+str(k)]=pred
    assert all(np.isfinite(v).all()for v in result.values())
    np.savez(root/'pred.npz',**result)
    write(root/'forecast.json',{f.name:sha(f)for f in [root/'pred.npz',*root.glob('grams*.npz')]})

"""Try to close the cut response under a directed causal recurrence in projected space."""
from p4580_trace import *
def history(x):
    c=np.zeros_like(x)
    for j in range(1,11):
        i=np.flatnonzero(pos==j)
        c[i]=x[i-1]+.65*c[i-1]
    return c
def local(s,f):
    z=take('x'+str(s),f)
    return (z[:,:,:-1]/z[:,:,-1:]).reshape(len(z),2,8,128)
def gdot(x,y):
    return np.einsum('ngd,ngd->g',x,y,dtype='f8')
def solve(xs,y):
    # Normalize training columns and stabilize nearly unidentifiable early steps.
    a=np.array([[gdot(x,t)for t in xs]for x in xs]).transpose(2,0,1)
    u=np.sqrt(np.diagonal(a,axis1=1,axis2=2).clip(min=1e-9))
    b=np.array([gdot(x,y)for x in xs]).T
    t=a/u[:,None,:]/u[:,:,None]+1.e-4*np.eye(len(xs))
    return (np.linalg.solve(t,(b/u)[...,None])[...,0]/u).T.astype('f4')
def step(xs,c):
    v=np.zeros_like(xs[0])
    for k,w in zip(xs,c):v+=k*w[:,None]
    return v
def score(x):
    return np.bincount(rid[boundary:]//4,weights=np.einsum('ngd,ngd->n',x,x,dtype='f8'),minlength=N)
boundary=int(length[:568].sum())
def run(f):
    old=slice(None,boundary);test=slice(boundary,None)
    emb=local(0,f)[:,0].copy();emb-=mean(emb[old])
    pre=history(emb)
    rho=np.einsum('ngd,ngd->ng',pre,emb)/np.maximum(1.e-9,np.linalg.norm(pre,axis=-1)*np.linalg.norm(emb,axis=-1))
    emb[first]=0
    fixed=[emb,pre,emb*rho[...,None],pre*rho[...,None]]
    d=np.zeros_like(emb)
    runs={};measures=[];coeff=[];results={}
    def vectors(state,sl):
        # Preserve name boundaries when evaluating a whole subset
        prev=np.zeros_like(state)
        for j in range(1,11):
            i=np.flatnonzero(pos[sl]==j)
            prev[i]=state[i-1]+.65*prev[i-1]
        return [state,prev,*[x[sl] for x in fixed]]
    for s in range(52):
        if s in (0,16,40):runs[s]=[d[test].copy()for _ in range(3)]
        truth=pair(local(s+1,f))
        delta=truth-d
        train=vectors(d[old],old)
        held=vectors(d[test],test)
        metrics=[score(delta[test])]
        row=[]
        for j,size in enumerate((4,6)):
            coeffs=solve(train[:size],delta[old])
            row.append(np.pad(coeffs,((0,6-size),(0,0))))
            metrics.append(score(delta[test]-step(held,coeffs)))
            for z in runs.values():
                z[j+1]+=step(vectors(z[j+1],test),coeffs)
        coeff.append(row)
        measures.append(metrics)
        d=truth
        if s+1 in (16,40,52):
            for start,z in runs.items():
                vals=np.stack([score(d[test]-v)for v in z]+[score(d[test])],1)
                q=boot(vals,splits['new'])
                results[f'{start}-{s+1}']=dict(againstCarry=ci(1-q[:,1:3]/q[:,:1]),againstZero=ci(1-q[:,:3]/q[:,3:]))
            print(clock(),f,s+1,results[f'0-{s+1}'],flush=True)
    for a,b0 in [(0,16),(16,40),(40,52)]:
        q=boot(np.stack(measures)[a:b0].sum(0).T,splits['new'])
        results[f'teacher{a}-{b0}']=ci(1-q[:,1:]/q[:,:1])
    np.savez(B/f'recurrence{f}.npz',coeff=coeff,step=measures)
    save80(f'recurrence{f}.json',results)
if __name__=='__main__':run(int(sys.argv[-1]))

"""Analytic constrained solve via Schur complement, exact endpoint constraints within tolerance."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits
from p4466_address import D,MODES,METHODS,LAM,NINE,loggers,inputs,k,pools,need,subjects,partitions,save

def inverse_solution(A,g):return cho_solve(cho_factor(A,lower=True),g)
def positive(M):
    # Dual max 1^T eta - eta^T M eta / 2 for target inequalities.
    L=np.linalg.cholesky((M+M.T)/2)
    v=np.ones(len(M))
    eta,_=nnls(L.T,np.linalg.solve(L,v),maxiter=500)
    y=M@eta
    need(np.min(y)>.9999 and max(abs(y[eta>0]-1),default=0.)<1e-4,'KKT')
    return eta
def solve(Z,shared,P,blocks,cols):
    import torch as t
    local=np.unique(np.concatenate([np.r_[x,y] for x,y in blocks]))
    ind=np.r_[P,local]
    dim=len(cols)
    x=Z[ind].double()
    if dim!=17408:x=x[:,cols].contiguous()
    count=len(P)
    lam=float(x[:len(shared)].square().sum()/len(shared))*LAM
    if dim<=512:
        data=x.cpu().numpy()
        gram=data[:count].T@data[:count]+np.eye(dim)*lam
        # R=(I + P^T P/lambda)^-1 applied to local vectors.
        B=inverse_solution(gram,data[count:].T)*lam
        G=data[count:]@B
    else:
        dot=(x@x.T).cpu().numpy()
        pp=dot[:count,:count].copy()
        pp.flat[::len(pp)+1]+=lam
        B=inverse_solution(pp,dot[:count,count:])
        G=dot[count:,count:]-dot[count:,:count]@B
    G=(G+G.T)/2
    take=np.zeros((len(local),len(blocks)))
    diagnostics=[]
    for n,(pos,neg) in enumerate(blocks):
        a=np.searchsorted(local,pos);b=np.searchsorted(local,neg)
        pmat=G[np.ix_(b,b)]+lam*np.eye(len(b))
        C=inverse_solution(pmat,G[np.ix_(b,a)])
        M=G[np.ix_(a,a)]-G[np.ix_(a,b)]@C
        M=(M+M.T)/2
        cond=float(np.linalg.cond(M))
        eta=positive(M)
        take[a,n]=eta
        take[b,n]=-C@eta
        diagnostics.append(dict(condition=cond,reg=lam,active=int((eta>0).sum()),guards=count+len(b)))
    if dim<=512:answer=t.from_numpy(B@take).cuda()
    else:
        wt=t.from_numpy(np.vstack([-(B@take),take])).cuda()
        answer=x.T@wt
    result=t.zeros((17408,len(blocks)),dtype=t.float64,device='cuda')
    result[cols]=answer
    return result,diagnostics
@threadpool_limits.wrap(limits=4)
def run(q,s):
    import torch as t
    log=loggers(D,1800)
    Z=inputs()
    ix=np.load(k.D/'prefix_map.npy')
    allcols=np.arange(17408)
    rand=np.sort(np.random.default_rng(4466).choice(17408,512,replace=False))
    save(D/'columns.json',dict(nine=NINE,random512=rand.tolist()))
    keys={};diags={}
    n=0
    for mode in MODES:
        for method in METHODS[1:]:
            train,P,blocks=pools(q,s,mode,method=='path',ix)
            if method in ['unit','mean']:
                mean=t.stack([Z[pos].double().mean(0) for pos,neg in blocks]).T
                if method=='unit':
                    col=mean[9998].clone()
                    need(float(col.abs().min())>1e-12,'single direction')
                    mean.zero_();mean[9998]=1/col
                else:mean/=mean.square().sum(0,keepdim=True)
                result=mean
                reports=[{} for _ in blocks]
            else:
                cols={'nine':np.array(NINE),'random512':rand}.get(method,allcols)
                result,reports=solve(Z,train,P,blocks,cols)
            key=mode+'_'+method
            keys[key]=result.T.cpu().numpy()
            diags[key]=reports
            n+=1
            log(key,n,23)
    F=Z[:2048].double()
    K=(F@F.T).cpu().numpy()
    eig=np.linalg.eigvalsh(K)
    need(eig.min()>0,'all final Gram')
    targets=np.zeros((2048,len(s['endpoints'])))
    for i,v in enumerate(s['endpoints']):targets[subjects(v),i]=1
    w=inverse_solution(K,targets)
    keys['exposed_all']=((t.from_numpy(w.T.copy()).cuda())@F).cpu().numpy()
    diags['oracle_condition']=float(eig[-1]/eig[0])
    log('oracle',19,23)
    save(D/'diagnostics.json',diags)
    np.savez(D/'keys.npz',**keys)
    # Only now score against excluded families, unused names and unseen frames.
    values=t.from_numpy(np.concatenate(list(keys.values()))).cuda()
    panels=[]
    for b,x in enumerate(Z.split(4096)):
        panels.append((values@x.double().T).cpu().numpy())
        if b%2==0:log('guards',20+b//2,23)
    matrix=np.concatenate(panels,axis=1)
    need(np.isfinite(matrix).all(),'finite')
    np.savez(D/'responses.npz',**dict(zip(keys,np.split(matrix,len(keys)),strict=True)))
    log('done',23,23)

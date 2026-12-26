from p4641_base import *
from p4638_dynamic import calc,rescale,contrastW,apply_grad,differentiate,dev,COL,rows38,sources
from scipy.optimize import minimize
def fit(x,g,y,old,both):
    # order target sci A/B, target alias A/B, neighbor sci A/B, neighbor alias A/B
    a=40 if both else 20
    C=x@x.T
    u=t.as_tensor(g.reshape(8,10,22,1024),device='cuda',dtype=t.float64)
    v=t.as_tensor(C.reshape(8,22,8,22),device='cuda')
    K=t.einsum('itjs,iqtd,jrsd->iqjr',v,u,u).reshape(80,80).cpu().numpy()
    R=np.insert(np.eye(10),9,0.,axis=0);opp=[j for j in range(11)if j!=5]
    D=np.kron(np.eye(a//10),R[5]-R[opp])
    off=np.zeros(80);A=np.eye(80,a)
    inv=np.linalg.pinv(K[40:,40:],rcond=1e-9)
    off[40:]=inv@(contrastW(old[4:])-contrastW(y[4:])).ravel()
    A[40:]=-inv@K[40:,:a];basis=A@D.T
    rhs=(1+y[:a//10,opp]-y[:a//10,5,None]).ravel()-D@K[:a]@off
    M=basis.T@K@basis;scale=np.sqrt(np.diag(M).clip(1.e-12))
    W=M/np.outer(scale,scale);p=rhs/scale
    def fun(z):
        r=W@z
        return z@(.5*r-p),r-p
    res=minimize(fun,np.zeros(a),jac=True,method='L-BFGS-B',bounds=[(0,None)]*a,options=dict(maxiter=2500,ftol=1.e-14,gtol=1.e-9,maxls=80))
    coef=off+basis@(res.x/scale)
    err=max(0,float(np.max(rhs-M@(res.x/scale))))
    assert err<.005 and np.isfinite(coef).all(),(res.message,err)
    w=np.einsum('bc,bctd->btd',coef.reshape(8,10),g).reshape(176,1024)
    if not both:assert not w[44:88].any()
    return w,err
def solve(x,grads,old,mid,drift,cap):
    # [base + gradient * U], two local models at 0 and 1/4.
    ids=[0,1,4,5,6,7];g=np.stack([a[ids] for a in grads])
    base=np.stack([contrastW(old),contrastW(mid)-drift*.25])[:,ids]
    offset=contrastW(old)[ids][None]-base
    gram=t.tensor((x@x.T).reshape(8,22,8,22)[ids][:,:,ids],device='cuda')
    u=t.as_tensor(g,device='cuda',dtype=t.float64)
    K=t.einsum('itjs,aiqtd,bjrsd->aiqbjr',gram,u,u).reshape(120,120).cpu().numpy()
    K=(K+K.T)/2
    teach=np.r_[0:20,60:80];protect=np.setdiff1d(np.arange(120),teach)
    group=K[np.ix_(protect,protect)]
    pinv=np.linalg.pinv(group,rcond=1e-9,hermitian=True)
    off=np.zeros(120);off[protect]=pinv@offset.ravel()[protect]
    support=np.zeros((120,40));support[teach]=np.eye(40)
    support[protect]=-pinv@K[np.ix_(protect,teach)]
    R=np.insert(np.eye(10),9,0.,axis=0)
    D=np.kron(np.eye(4),R[5]-np.delete(R,5,axis=0))
    span=support@D.T
    rhs=1-D@(base.ravel()[teach]+K[teach]@off)
    Y=span.T@K@span
    scale=np.sqrt(np.diag(Y).clip(1.e-14))
    Q0=Y/np.outer(scale,scale);Q0=(Q0+Q0.T)/2;b=rhs/scale
    def f(z):
        v=Q0@z
        return z@(.5*v-b),v-b
    opt=minimize(f,np.zeros(40),jac=True,method='L-BFGS-B',bounds=[(0,None)]*40,options=dict(maxiter=4000,ftol=1e-14,gtol=1e-9,maxls=80))
    alpha=off+span@(opt.x/scale)
    U=np.zeros((8,22,1024));U[ids]=np.einsum('abc,abctd->btd',alpha.reshape(2,6,10),g)
    U=U.reshape(176,1024);n=calc(U,x);ratio=min(1,cap/max(n,1.e-10))
    def errors(a):
        return [max(0,float(np.max(1-D@(base.ravel()[teach]+K[teach]@a)))),float(abs(K[protect]@a-offset.ravel()[protect]).max())]
    return U*ratio,dict(raw=float(n),converged=bool(opt.success),cond=float(np.linalg.cond(group)),pre=errors(alpha),post=errors(alpha*ratio))
def data():
    doc=read(L/'design.json');pp,ids,order=rows38(doc);A,B=sources(I),sources(L)
    rows=[j for i,k,z in pp for j in [i,i+1,k,k+1]]
    h,last=inp([doc['rows'][j] for j in rows for q in (0,1)]);del h
    h=dev(np.stack([src[j][0]for j in rows for src in (A,B)]))
    g=np.stack([src[j][1]for j in rows for src in (A,B)]).reshape(-1,8,10,22,1024)
    pack=np.load(L/'update1/adapters.npz')
    x=pack['X'].astype(float);u=pack['U'].astype(float)
    y=np.load(L/'update1/path.npz')['start']
    gold=np.array([doc['rows'][a]['gold'] for a,b,e in pp])
    assert not u[:,0,44:88].any()
    return h,last,g,x,u,y,gold,pp
def summary(g,x,d,gold):
    slope=np.array([apply_grad(u,z,a)for u,z,a in zip(d,x,g)])
    orange=np.stack([a[:,5]-(a[:,COL.index(c)]if c!=9 else 0)for a,c in zip(g,gold)])
    return slope,orange
def lead(z):return np.insert(z,9,0.,axis=-1).argmax(-1)
def files():
    return [L/'update1/adapters.npz',L/'update1/info.json',L/'guard.json',Z/'seal.json',Z/'protocol.md',Path(__file__),Z/'probe1/tape.npz',Z/'probe1/adapters.npz',Z/'probe1/info.json']
def probe(rr):
    assert not (Z/'pathlock.json').exists()
    h,last,g,x,u,y,gold,pp=data()
    cap=read(L/'update1/info.json')['cap']
    def project(i,v):return rescale(v,x[i],min(cap,calc(v,x[i])))
    d=[];both=[];errors=[]
    for i,z in enumerate(x):
        for target,b in [(d,False),(both,True)]:
            a,err=fit(z,g[i],y[i],y[i],b)
            target.append(project(i,a));errors.append(err)
    d=np.array(d,dtype='f').astype('d');assert not d[:,44:88].any() and not (gold==5).any()
    s.log('orange gradients',20)
    m,a=differentiate(h,last,x,d*.25,1)
    v0,b0=summary(g,x,d,gold);v1,b1=summary(a,x,d,gold)
    times=np.array([.5,.75,1])[:,None,None,None];r=times-.25
    fixed=contrastW(m)+r*v1;quad=fixed+2*r*r*(v1-v0)
    pred=lead(quad)
    feasible=(pred[:,:,:2]==5).all(2)&(pred[:,:,4:]==y[:,4:].argmax(-1)).all(2)
    pick=np.where(feasible.any(0),times.ravel()[feasible.argmax(0)],0.)
    np.savez(s.out/'tape.npz',direction=d,old=y,q=m,b0=b0,b1=b1,v0=v0,v1=v1,quad=quad,fixed=fixed,linear=contrastW(y)+times*v0,secant=contrastW(m)+4*r*contrastW(m-y),pick=pick)
    cap=read(L/'update1/info.json')['cap'];bundle=[];audit=[]
    for i,z in enumerate(x):
        step,info=solve(z,[g[i],a[i]],y[i],m[i],v1[i],cap)
        n=calc(step,z)
        corr,err=fit(z,a[i],m[i],y[i],False);errors.append(err)
        bundle.append([step,rescale(d[i],z,n),rescale(.25*d[i]+corr,z,n),pick[i]*d[i],d[i],rescale(both[i],z,n)])
        audit.append(info)
        if i%10==0:s.log('solve '+str(i),80+i//3)
    pack=np.array(bundle,dtype='f')
    assert np.isfinite(pack).all() and not pack[:,:5,44:88].any()
    norm=np.array([[calc(k,z) for k in w]for w,z in zip(pack,x)])
    assert abs(norm[:,:3]-norm[:,:1]).max()<.0002
    np.savez(s.out/'adapters.npz',U=pack)
    write(s.out/'info.json',dict(panel=pp,arms=['two','static','dynamic','screen','ray','explicit'],fit_error=max(errors),audit=audit,norm=norm.tolist()))
    write(Z/'pathlock.json',dict(time=time.strftime('%F %T'),files={p.relative_to(ROOT).as_posix():sha(p)for p in files()}))
def measure(rr):
    p=valid41('probe1');lock=read(Z/'pathlock.json')
    for k,v in lock['files'].items():assert sha(ROOT/k)==v
    assert lock['time']<read(s.out/'plan.json')['start']
    h,last,g,x,u,y,gold,pp=data();del g
    j=int(sys.argv[2][-1]);dose=(j+1)*.25
    d=np.load(p/'tape.npz')['direction']
    m,a=differentiate(h,last,x,d*dose,j)
    v,b=summary(a,x,d,gold)
    np.savez(s.out/'step.npz',y=m,b=b,v=v,dose=dose)
if __name__=='__main__':run41(probe if sys.argv[2]=='probe1'else measure)


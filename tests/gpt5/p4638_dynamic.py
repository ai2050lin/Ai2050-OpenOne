from p4638_gradients import *
from p4637_dynamic import calc,rescale,contrastW
def apply_grad(U,x,g):
    return np.einsum('rcpd,rpd->rc',g,((x@x.T)@U).reshape(8,22,1024))
from scipy.optimize import minimize
def fit(x,g,y,old,both):
    # order target sci A/B, target alias A/B, neighbor sci A/B, neighbor alias A/B
    a=40 if both else 20
    C=x@x.T
    u=t.as_tensor(g.reshape(8,10,22,1024),device='cuda',dtype=t.float64)
    v=t.as_tensor(C.reshape(8,22,8,22),device='cuda')
    K=t.einsum('itjs,iqtd,jrsd->iqjr',v,u,u).reshape(80,80).cpu().numpy()
    R=np.insert(np.eye(10),9,0.,axis=0);opp=[j for j in range(11)if j!=1]
    D=np.kron(np.eye(a//10),R[1]-R[opp])
    off=np.zeros(80);A=np.eye(80,a)
    inv=np.linalg.pinv(K[40:,40:],rcond=1e-9)
    off[40:]=inv@(contrastW(old[4:])-contrastW(y[4:])).ravel()
    A[40:]=-inv@K[40:,:a];basis=A@D.T
    rhs=(1+y[:a//10,opp]-y[:a//10,1,None]).ravel()-D@K[:a]@off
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
def differentiate(h,last,X,U,stage):
    # Q, K, X and the prefix through the B28 input do not change on a V-only edit.
    delta=dev(np.stack([((x@x.T)@u).reshape(8,22,1024) for x,u in zip(X,U)])).flatten(0,1)
    with t.no_grad():
        with s.layers(28)as ls:
            l=ls[0];z=h.clone()
            for j in range(0,len(z),18):
                r=slice(j,j+18)
                c=l.self_attn.v_proj.register_forward_hook(lambda m,args,v:v+delta[r])
                try:z[r]=s.block(l,z[r])
                finally:c.remove()
        xs=[]
        for k in range(29,40):
            xs.append(z.cpu());s.fwd(z,k,24)
            if k in [33,39]:s.log('step '+str(stage)+' B'+str(k),28+k-28)
    z.requires_grad_(True);f=s.score(z,last)[:,:11]
    y=f.detach().cpu().numpy().astype(float)
    diff=label(f);b=t.stack([t.autograd.grad(diff[:,i].sum(),z,retain_graph=i<9)[0]for i in range(10)],1)
    del z,diff,f
    for k in range(39,27,-1):
        v=xs.pop().cuda()if k>28 else h
        if k==28:grad=t.empty((len(v),10,22,1024),device='cuda')
        with s.layers(k)as ls:
            l=ls[0]
            for j in range(0,len(v),24):
                r=slice(j,j+24);q=v[r].detach().requires_grad_();hold=[]
                def save(m,args,u):
                    hold.append(u+delta[r]);return hold[0]
                if k==28:c=l.self_attn.v_proj.register_forward_hook(save)
                try:a=s.block(l,q)
                finally:
                    if k==28:c.remove()
                for p in range(10):
                    d=t.autograd.grad(a,hold[0]if k==28 else q,b[r,p],retain_graph=p<9)[0]
                    (grad if k==28 else b)[r,p].copy_(d)
        if k in [37,32,28]:s.log('step '+str(stage)+' gradient '+str(k),40+(40-k)*3)
    return y.reshape(-1,8,11),grad.cpu().numpy().reshape(-1,8,10,22,1024)

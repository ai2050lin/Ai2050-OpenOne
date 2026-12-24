"""All rival margins in a ten-contrast basis. No hidden questions enter the fit."""
from p4607_base import *
from scipy.sparse import block_diag
from scipy.optimize import minimize
ARMS=['XY','YX','UV','VU','dXY','dYX']
def mask7(k,it):
    return (np.arange(32)//(2 if 'X'in k else 4))%2==int(k[-2+it] in 'YV')
def old7():
    ix,z,_=design6()
    return np.load(G/'base.npy')[ix].argmax(-1)
def axes7(h):
    a=np.eye(11)[:,:10]
    return np.stack([a[v]-np.delete(a,v,axis=0)for v in h])
def norm7(G):
    sd=np.sqrt(G.diagonal())
    return G/sd[:,None]/sd[None,:],sd
def solve7(H,s,z,h,y,k,it,step):
    # s ordered as teacher 32, then 128 protected
    T=np.arange(32);P0=np.arange(32,len(s));m=mask7(k,it).astype(float)
    target=fc(s[:32],z[:32]);axes=axes7(h[32:])
    dual=k.startswith('d')
    protect=np.stack([fc(s[32:],a) for a in [z[32:],8-z[32:]]],1)if dual else axes
    L=block_diag([*target[:,None,:],*protect],format='csr')
    C,sd=norm7(L@(L@H).T)
    lam=.0001
    C=(C+C.T)*.5
    A=C[:32,:32]+np.eye(32)*lam
    B=C[32:,:32];E=np.linalg.solve(A,m)
    base=np.sqrt(E@C[:32,:32]@E)
    def delta(r):
        return np.einsum('nij,nj->ni',axes,r[32:,:10]-r[32:,10:])
    want=np.maximum(.1,.8*delta(y));init=delta(s)
    if dual:
        beta=np.linalg.solve(C+np.eye(len(C))*lam,np.r_[m,np.zeros(len(C)-32)])
        nit=0;err=0.
    else:
        slack=(want-init).ravel()/sd[32:]/step
        D=np.linalg.solve(A,B.T)
        M=np.ascontiguousarray(C[32:,32:]-B@D+np.eye(len(B))*lam)
        M=(M+M.T)*.5
        v=np.zeros(len(B));length=base
        for nit in range(1,7):
            q=slack*length-B@E
            def fun(v):
                p=M@v
                return .5*(p@v)-q@v,p-q
            res=minimize(fun,v,method='L-BFGS-B',jac=True,bounds=[(0,None)]*len(v),
                         options=dict(maxiter=600,gtol=2e-8,ftol=1e-13))
            v=res.x;err=float(np.max(abs(np.minimum(v,M@v-q))))
            beta=np.r_[E-D@v,v];new=np.sqrt(beta@C@beta)
            if abs(new-length)<1e-4*length:break
            length=new
    b0=L.T@(beta/sd);coef=b0*(step/np.sqrt(b0@H@b0))
    pred=(H@coef).reshape(-1,10)
    out=init+np.einsum('nij,nj->ni',axes,pred[32:])
    need(np.isfinite(pred).all() and abs(coef@H@coef-step*step)<1e-5,'fit')
    stats=dict(iterations=nit,kkt=err,minMargin=float(out.min()),viol=int((out<want-1e-3).sum()),
               neg=int((out<0).sum()),active=int((abs(beta[32:])>1e-7).sum()),
               predictedGain=float(np.mean(np.sum(pred[:32]*target,1)[m>0])))
    # Same assigned new colour for both members of each pair.
    f=block_diag([*target[:,None,:],*fc(s[32:64],z[32:64])[:,None,:]],format='csr')
    C0,st=norm7(f@(f@H[:640,:640]).T)
    return coef.reshape(-1,10),pred,stats,C0,st
def take7(j):return split6(j)[2]
def indices7(sub):return (sub[:,None]*10+np.arange(10)).ravel()
def fit7(H,s,sub,k,it,step):
    ix,z,_=design6();h=old7();y=np.load(SS/'scores.npy')
    return solve7(H,s,z[sub],h[sub],y[sub],k,it,step)
def initial(tag):
    d=ok7(tag);H=np.load(d/'H.npy');s=np.load(d/'s.npy')
    for j in (0,1):
        sub=take7(j);ii=indices7(sub);a=H[np.ix_(ii,ii)]
        for k in ARMS:
            print(k,j,fit7(a,s[sub],sub,k,0,2.4)[2],flush=True)
if __name__=='__main__':initial(sys.argv[1])

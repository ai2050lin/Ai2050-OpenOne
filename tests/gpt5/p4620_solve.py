from p4619_predict import *
import time
from scipy.optimize import minimize
B=P/'p4620'
def checked(tag):
    d=B/tag
    for k,h in read(d/'done.json').items():assert sha(d/k)==h,k
    return d
def solve(K,b,cap,r,mode):
    # Columns are orthogonal directions in the span of actual q5 loss gradients.
    e,V=np.linalg.eigh((K+K.T)/2);use=e>1e-8*e[-1]
    root=V[:,use]*np.sqrt(e[use])
    assert e[0]>-1e-5*e[-1]
    ix=[r,r+2];other=[1-r,3-r]
    A=[];t=[];p=[]
    def add(row,j,sign=1,teacher=False):
        k=4*row+j
        base=sign*b[k]
        A.append(sign*root[k])
        t.append((3-base) if teacher else min(2,max(0,base*.5))-max(0,base))
        p.append(1 if teacher else 4)
    for j in ix:add(0,j,teacher=True);add(1,j,teacher=True)
    if mode:
        for j in other:add(0,j,-1);add(2,j)
        for j in range(4):
            add(3,j);add(6,j)
            if mode==2:add(4,j)
    A=np.asarray(A);t=np.asarray(t);p=np.asarray(p)
    def fun(w):
        residual=np.minimum(A@w-t,0)
        return ((p*residual)@residual+.03*w@w)/100,(2*(p*residual)@A+.06*w)/100
    result=minimize(fun,np.zeros(root.shape[1]),jac=True,method='SLSQP',constraints=dict(type='ineq',fun=lambda w:cap**2-w@w,jac=lambda w:-2*w),options=dict(ftol=1e-10,maxiter=600))
    w=result.x
    if not result.success:raise ValueError(result.message)
    assert np.linalg.norm(w)<=cap+.0001
    c=(V[:,use]/np.sqrt(e[use]))@w
    assert abs(c@K@c-w@w)<1e-5
    return c
def predict(y,lab,cross,old):
    prev=np.load(N/'predict.npz');ix=prev['idx'];fold=prev['fold']
    pre=y[:,[0,2,1,3],:11]
    leaf=y[:,[4,6,5,7],:11]
    order=y[:,[8,10,9,11],11:];diff=order[...,0]-order[...,1]
    alt=lab[:,4,:,0]==11
    v=np.einsum('zij,zrj->zri',cross[:,16:20],old)*np.where(alt[:,None],1,-1)
    side=np.stack([np.stack([v[:,r,r],v[:,r,2+r],v[:,r,1-r],v[:,r,3-r]],1)for r in range(2)],1)
    own=side[:,:,:2].reshape(-1,4);nei=side[:,:,2:].reshape(-1,4)
    target=np.concatenate([center(pre),center(leaf),diff[...,None],own[...,None],nei[...,None]],2).reshape(-1,25)
    assert np.array_equal(ix,(4*test[:,None]+[0,2,1,3]).flatten())
    sim=features();pp=[]
    for k in [sim[0],sim[2],sim[3],statekernel(8),statekernel(19)]:
        def sub(v):return k[v][:,v]
        K=(sub(ix)*2+sub(ix^1)+sub(ix^2))/4
        K+=.25*np.equal.outer(ix%4//2,ix%4//2)+.25*np.equal.outer(g[ix//4],g[ix//4])
        pp.append(fit(K,K,target,fold).reshape(51,2,2,25))
    np.savez(B/'forecast.npz',prior=prev['pred'],extra=pp,source=target,ix=ix,fold=fold,ref=side)
def main():
    check_write(B,1<<25);assert not (B/'lock.json').exists()
    u=checked('capture1');d=checked('geometry1')
    y=np.load(u/'base.npy')[:612].reshape(51,12,13).astype(float)
    lab=np.load(u/'labels.npy')
    val=np.take_along_axis(y.reshape(51,3,4,13)[:,[0,0,0,1,2,1,1]],lab,-1)
    b=(val[...,0]-val[...,1]).reshape(51,28)
    matrix=np.load(d/'k.npz');K=matrix['K'];old=np.load(L/'adapter.npz')
    caps=old['norms'][2]
    coeff=np.array([[[solve(K[z],b[z],caps[z,r],r,mode)for r in range(2)] for z in range(51)]for mode in range(3)])
    norms=np.sqrt(np.einsum('mzri,zij,mzrj->mzr',coeff,K,coeff))
    rise=np.einsum('mzri,zij->mzrj',coeff,K)
    print('norm',norms.mean((1,2)),'ratio',(norms/caps).mean((1,2)))
    np.savez(B/'solver.npz',coeff=coeff,norm=norms,change=rise,base=b,caps=caps)
    predict(y,lab,matrix['cross'],old['coeff'][2])
    files=[B/x for x in ('forecast.npz','solver.npz','solver.md','seal.json')]+[Path(__file__),N/'predict.npz',u/'done.json',d/'done.json']
    write(B/'lock.json',dict(time=time.strftime('%F %T'),files={str(f.relative_to(ROOT)):sha(f)for f in files}))
if __name__=='__main__':main()

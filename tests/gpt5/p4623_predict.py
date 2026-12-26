from p4623_learn import *
def loaded():
    d=checked23('learn1');v,n,h,last=layout()
    del h
    h=t.from_numpy(np.load(d/'h19.npy')).cuda()
    assert h.shape==(n*32,s.W,s.H)
    A=t.from_numpy(np.load(d/'assoc.npz')['D']).cuda()
    return v,n,h,last,A
def solve(K):
    n=len(K)
    w=np.zeros((n,2,4,2,24))
    for z,ctrl,state,i in np.ndindex(n,2,4,2):
        j=(8 if state==3 else 0)+i
        a=w[z,ctrl,state,i];a[j]=1
        if ctrl:a[j^1]=-K[z,j,j^1]/K[z,j^1,j^1]
        l=a@K[z]@a
        assert l>1.e-10
        a*=.8/np.sqrt(l)
        if ctrl:assert abs(a@K[z,:,j^1])<1e-6
    assert np.array_equal(w[:,:,0],w[:,:,1]) and np.array_equal(w[:,:,0],w[:,:,2])
    assert np.all(np.isfinite(w))
    return w
def forecast(K,w):
    # positions s*8+q*4+0/1 Latin and 2/3 common, responses for A and B edits
    pred=[]
    for q in range(2):
        ix=np.array([0,1,2,1])*8+q*4
        J=K[:,ix+2]-K[:,ix+3]
        y=np.einsum('nsj,ncsij->ncsi',J,w)
        pred.append(y-y[:,:,:1])
    return np.stack(pred)
def run():
    with t.no_grad():
        v,n,h,last,A=loaded()
        j=index(n,0,4);k=index(n,8,16)
        X,_=tap(h[j]);T,x=tap(h[k]);del h,_
        x=x.view(n,8,s.W,s.H)
        delta=[]
        for z in range(n):
            a=link(A[z],X[4*z:4*z+4])
            delta.append(F.linear(T[8*z:8*z+8],a))
        delta=t.stack(delta)
        u=t.stack([x,x+delta,x-delta],1).flatten(0,2)
        del x,delta,a
        end=last[k].reshape(n,8)[:,None].expand(n,3,8).flatten()
        cache=fwd(u,True,8,.72)
        y=s.score(u,end).view(n,3,8,13).cpu().numpy()
        expected=np.load(checked23('screen1')/'scores.npy')[np.array([p['ids']for p in v])].transpose(0,2,1,3).reshape(n,4,13)
        replay=float(abs(y[:,0,:4]-expected).max())
        print('q5 replay',replay);assert replay<.002
        labs=np.array([[p['target'],p['gold']]for p in v]).repeat(24,0)
    grad=backward(u,end,np.arange(n*24),labs,cache,24,12).view(n,24,s.W,s.H)
    with t.no_grad():
        matrices=[];angles=[];J=[]
        for z in range(n):
            a=link(A[z],X[4*z:4*z+4])
            p=T[8*z:8*z+8].repeat(3,1,1)
            d=grad[z]
            K=gram(p,d,p,d).cpu().numpy()
            matrices.append((K+K.T)/2)
            angles.append((F.linear(p,a)*d).sum((1,2)).cpu().numpy())
            if z%10==0:s.log('joint kernel '+str(z),85+z//5)
        K=np.stack(matrices);W=solve(K)
        pred=forecast(K,W)
        np.save(s.out/'grad.npy',grad.cpu().numpy())
        np.savez(s.out/'forecast.npz',K=K,W=W,y=y,pred=pred,angle=angles)
        write(s.out/'audit.json',dict(replay=replay,source=sha(V/'lock.json'),layout=['none','trueFrozen','swapFrozen','trueDynamic']))
if __name__=='__main__':start23(run)

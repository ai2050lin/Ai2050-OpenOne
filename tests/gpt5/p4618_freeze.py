from p4617_freeze import *
L=P/'p4618'
def tm(x):
    out=[]
    for j in [0,1]:
        u=x[:,2*j:2*j+2,2-2*j:4-2*j]
        a=(u[:,:,0]-u[:,:,1])/2
        out.append(np.stack([(a[:,0]-a[:,1])/2,a.mean(1)],-1))
    return np.stack(out,1)
def statekernel(j):
    a=np.load(J/'capture2'/('h%d.npy'%j),mmap_mode='r')
    rows=read(J/'rows.json')
    vv=[]
    for i,r in enumerate(rows):
        if i%8<4:continue
        v=a[i,r['start']:r['end']].astype(float)
        vv.append([v[0],v[-1],v.mean(0)])
    m=np.stack(vv);m/=np.linalg.norm(m,axis=2,keepdims=True)
    return sum(x@x.T for x in m.transpose(1,0,2))/3
def predict():
    check_write(L,1<<26);assert not (L/'lock.json').exists()
    for f,h in read(L/'seal.json').items():assert sha(ROOT/f)==h
    k=np.load(J/'capture2/kernel.npy')
    y=tm(k[:,:4,4:])
    b=np.load(J/'route1/scores.npy').astype(float)
    target=center(b[6]+b[0]-b[2]-b[4])
    sims=features()
    kernels=[sims[0],sims[2],sims[3],statekernel(8),statekernel(19)]
    p=[];q=[];fold=families%4
    for s in kernels:
        route=[];gradient=[]
        for j in (0,1):
            ix=np.arange(404).reshape(101,4)[:,2*j:2*j+2].flatten()
            sub=s[ix][:,ix]
            route.append(fit(sub,sub,target[:,2*j:2*j+2].reshape(202,11),fold.repeat(2)).reshape(101,2,11))
            def pair(x,b):
                ids=np.arange(404).reshape(101,4)[:,2*x:2*x+2].flatten()
                z=s[ids][:,ids].reshape(101,2,101,2)
                return (z[:,0,:,0]+b*z[:,0,:,1]+b*z[:,1,:,0]+z[:,1,:,1])/2
            D=pair(1-j,-1);H=pair(j,-1)*D;U=(1+pair(j,1))*D/3
            # M is odd; T is invariant under joint swap. Center T only.
            m=np.zeros(101)
            for f in range(4):
                te=fold==f;tr=~te
                m[te]=U[te][:,tr]@np.linalg.solve(U[tr][:,tr]+.1*np.eye(tr.sum()),y[tr,j,1])
            gradient.append(np.stack([fit(H,H,y[:,j,0],fold),m],-1))
        p.append(np.stack(gradient,1));q.append(np.concatenate(route,1))
    np.savez(L/'prediction.npz',tm=p,interaction=q,methods=['mean','lex','emb','hs8','hs19'],fold=fold)
    write(L/'lock.json',dict(time=time.strftime('%F %T'),files={p.relative_to(ROOT).as_posix():sha(p)for p in [L/'prediction.npz',L/'seal.json',L/'rows.json',L/'protocol.md',L/'words.json',Path(__file__),Z/'parts.json']}))
    print(np.shape(p),np.shape(q))
if __name__=='__main__':predict()

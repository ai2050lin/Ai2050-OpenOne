from p4623_base import *
def panel():
    for k,v in read(V/'lock.json').items():assert sha(V/k)==v
    return read(V/'pairs.json')
def layout():
    v=panel();n=len(v)
    rows=[r for p in v for r in p['rows']]
    x,last=engine.inputs([r['ids']for r in rows]);return v,n,x,last
def namehead(v):
    tokens,lab=np.unique([[r['positive'],r['negative']]for p in v for r in p['rows'][:8]],return_inverse=True)
    head=s.load('lm_head.weight',tokens.tolist())
    def score(a,k):return s.net.model.norm(a[t.arange(len(a),device='cuda'),k])@head.T
    return score,lab.reshape(len(v),8,2)
def index(n,m,k):
    return (np.arange(n)[:,None]*32+np.arange(m,k)).flatten()
def link(d,x):
    return d.flatten(0,1).T@x.flatten(0,1)
def run():
    with t.no_grad():
        v,n,h,last=layout()
        for j in range(19):
            s.fwd(h,j,40)
            if j%2==0:s.log('prefix '+str(j),1+j)
        np.save(s.out/'h19.npy',h.cpu().numpy())
        ix=index(n,0,4)
        T,x=tap(h[ix]);del h
        cache=fwd(x,True,20,.75)
        head,lab=namehead(v)
    d=backward(x,last[ix],np.arange(n*4),lab[:,:4].reshape(-1,2),cache,36,8,head)
    with t.no_grad():
        allD=[];stats=[]
        for z in range(n):
            sl=slice(z*4,z*4+4)
            K=gram(T[sl],d[sl],T[sl],d[sl]).cpu().numpy()
            w=np.linalg.pinv(K,rcond=1e-6,hermitian=True)@np.full(4,5.)
            w/=max(1.,np.sqrt(w@K@w))
            D=d[sl]*t.as_tensor(w,dtype=t.float32,device='cuda')[:,None,None]
            norm=float(link(D,T[sl]).double().norm())
            assert norm<1.002
            stats.append([norm,*(K@w)]);allD.append(D)
        np.savez(s.out/'assoc.npz',D=t.stack(allD).cpu().numpy(),stats=stats)
        write(s.out/'audit.json',dict(n=n,lock=sha(V/'lock.json'),width=s.W))
if __name__=='__main__':start23(run)

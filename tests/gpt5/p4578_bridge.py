"""Evaluate signed state transitions h8 -> h20, separating clean vs paired predictors."""
from p4578_forecast import *
def raw(f):
    h=np.load(D77/f'h8_{f}.npy',mmap_mode='r')
    def sumname(j):
        v=(h[:,j].astype('u4')<<16).view('f4')
        return (v*mask[...,None]).sum(1)
    n=sumname(0)
    q=(np.load(D77/f'query_{f}.npy').astype('u4')<<16).view('f4')
    return np.concatenate([n[:,None],q,(n-sumname(1))[:,None]],axis=1)
def output(f,slot):
    if slot>=7:return targets(f)[:,[0,1][slot-7],3]
    u=np.load(D/f'hs20_{f}.npy',mmap_mode='r')
    y=(u[:,:2,slot].astype('u4')<<16).view('f4')
    return y[:,0]-y[:,1]
def sse(x):
    x=x.reshape(N-142,4,-1)
    def energy(a):return (a*a).sum((1,2),dtype='f8')
    w=x.copy()
    for k in np.unique(gen[142:]):
        j=gen[142:]==k
        w[j]-=mean(w[j])
    return np.stack([energy(x),energy(w),energy(x[:,::2]-x[:,1::2])],1)
def bridge(src):
    check(OUT78/'bridge_scope.json','a3087220f076d402bb62252af1f0055967eaaab50575a6c2d40211e137c9a035')
    t0=__import__('time').monotonic()
    x=[raw(f) for f in range(2)]
    def kernel(pair):
        v=np.concatenate([pair[src][:L],pair[0][L:],pair[1][L:]],0)
        v-=v[:L].mean(0)
        v/=np.maximum(1.e-8,np.linalg.norm(v,axis=-1,keepdims=True))
        return v.astype('f8')@v[:L].astype('f8').T
    c,n,q,d=[kernel([v[:,i]for v in x])for i in range(4)]
    del x
    a=np.load(A/'input.npz')
    cat=length*4+np.arange(len(length))%4
    cat=np.r_[cat,cat[L:]]
    kernels=dict(mean=np.zeros_like(c),lengthForm=(cat[:,None]==cat[None,:L]).astype(float),
      embedding=kernel([a['emb']]*2),pred8=kernel([a['pred']]*2),name8=c,query8=(n+q)/2,
      add8=(c+n+q)/3,prod8=(c+n+q+c*n+c*q+n*q)/6,paired=d,
      pairAdd=(d+n+q)/3,pairProd=(d+n+q+d*n+d*q+n*q)/6)
    keys=list(kernels)
    matrices=[]
    for k in kernels.values():
        coeff=la.solve(k[:L]+np.eye(L),k[L:].T,assume_a='pos').T
        matrices.append(coeff.astype('f4'))
    del kernels
    table=np.empty((2,9,len(keys)+1,N-142,3))
    stateonly='states' in sys.argv
    part=OUT78/f'partial{src}.npy'
    begin=0
    if not stateonly and part.exists():
        table[:,:7]=np.load(part)
        begin=7
    for slot in range(begin,7 if stateonly else 9):
        y=[output(f,slot)for f in range(2)]
        train=y[src][:L];mu=train.mean(0)
        for f in range(2):table[f,slot,-1]=sse(y[f][L:])
        for j,mat in enumerate(matrices):
            fit=(mat@(train-mu).astype('f4')).reshape(2,-1,len(mu))+mu
            for f in range(2):table[f,slot,j]=sse(y[f][L:]-fit[f])
        dt=__import__('time').monotonic()-t0
        msg=f'{clock()} train T{src} slot {slot+1}/9 elapsed {dt:.1f}s ETA {dt*(8-slot)/(slot+1):.1f}s'
        print(msg,flush=True)
        with (OUT78/f'bridge{src}.log').open('a')as o:print(msg,file=o,flush=True)
    if stateonly:
        np.save(part,table[:,:7])
        a=table[:,:7].sum((1,4))
        print('preview',keys,1-a[:,:-1]/a[:,[-1]])
        return
    np.save(OUT78/f'loss{src}.npy',table)
    data={}
    ids=splits['new']
    for f,t in enumerate(table):
        total=t[:7].sum(0,keepdims=True)
        val=np.concatenate([total,t],0)
        w=boot(np.pad(val.transpose(2,0,1,3),[(142,0),(0,0),(0,0),(0,0)]),ids).reshape(4001,10,len(keys)+1,3)
        g=1-w[:,:,:-1]/w[:,:,[-1]]
        data[str(f)]={key:ci(g[:,:,j]) for j,key in enumerate(keys)}
        for i,j in [('prod8','add8'),('pairProd','pairAdd'),('pairProd','paired'),('prod8','name8'),('paired','prod8')]:
            data[str(f)][i+'-'+j]=ci(g[:,:,keys.index(i)]-g[:,:,keys.index(j)])
        print(src,f,'G on 7 positions',np.round(g[0,0,:,0],4))
    save(OUT78/f'bridge{src}.json',dict(results=data,keys=keys,code=sha(Path(__file__)),
      order='all7, 7 suffix tokens, delta ABC, delta B13. Within each: total, within genus, focus. Triple point/lo/hi. paired inputs require cut stream.'))
if __name__=='__main__':
    with threadpool_limits(limits=4):bridge(int(sys.argv[-1]))

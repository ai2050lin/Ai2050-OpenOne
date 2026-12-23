"""Input-only forecasting of h8 increments and paired changes on crossing the prompts."""
from p4577_base import *
import p4575_positions as prev
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def design(x,p):
    z=unit(x)
    c=np.zeros_like(z)
    for j in range(1,11):
        k=np.where(p>=j)[0]
        c[k]+=z[k-j]*(.65**(j-1))
    return z,unit(c),p
def kernel(left,right,method):
    x,c,p=left;z,v,q=right
    a=x@z.T
    b=c@v.T
    bias=1+(p[:,None]==q[None,:]).astype('f4')/16
    both=((p[:,None]==0)&(q[None,:]==0)).astype('f4')
    if method=='own':return bias+a
    if method=='weighted':return bias+.75*a+.25*b+.25*both
    if method=='interaction':return bias+.5*a+.25*b+.25*a*b+.5*both
    raise KeyError(method)
def run():
    ensure()
    old=prev.field('state',0,0)
    j=np.flatnonzero((prev.owner<1336)&(prev.owner%2==0))
    train=design(old[j],prev.loc[j])
    previous=prev.field('state',7,-1)-old
    y=(previous[j]+previous[j+prev.lens[prev.owner[j]]])*.5
    grid=np.zeros((N*4,11,5120),dtype='f4')
    grid[:568][mask[:568]]=old[prev.start[1336]:][np.concatenate([np.tile(np.arange(i,i+l),2)for i,l in zip(prev.start[1336:]-prev.start[1336],prev.lens[1336:])])]
    grid[568:]=(np.load(R/'causal1/local/name0.npy').astype('u4')<<16).view('f4')
    E=grid[mask]
    del old,grid,previous
    piece=np.where(mask)[1]
    ptr=np.r_[0,length.cumsum()[:-1]]
    test=design(E,piece)
    # Repeated frames have identical embeddings; generate the prediction once for each name.
    one=np.where(np.repeat(np.arange(len(length))%2==0,length))[0]
    xt=tuple(u[one] for u in test)
    def reduce(x):return np.add.reduceat(x,ptr,0)
    def demean(a):
        z=a.reshape(N,4,-1).copy()
        for g in np.unique(gen):
            k=gen==g;z[k]-=mean(z[k])
        return z.reshape(len(a),-1)
    truth=[readh(f)[:,0][mask]-E for f in (0,1)]
    data={};errs={};fixed={}
    for name in ('own','weighted','interaction'):
        K=kernel(train,train,name)
        coeff=la.solve(K+np.eye(len(K),dtype='f4'),y,assume_a='pos')
        tmp=kernel(xt,train,name)@coeff
        v=np.empty_like(E)
        v[one]=tmp
        v[np.repeat(np.arange(len(length))%2==1,length)]=tmp
        def summarize(pred,real):
            err=pred-real
            delta=reduce(err)
            return np.stack([mse(delta),mse(demean(delta)),np.add.reduceat(mse(err),ptr)/length],1)
        sc=np.stack([summarize(v,t)for t in truth],1)
        fixed[name]=sc
        print(clock(),name,sc.mean(0),flush=True)
        if name=='interaction':base=v
        else:del v
    need(np.allclose(np.stack([fixed[k][568:,1] for k in fixed],1),np.load(R/'analysis/mse.npy')[:,[0,3,4]],rtol=2.e-4,atol=1.e-6),'P4576 forecast')
    for key,ids in splits.items():
        if key=='all':continue
        data[key]={}
        for name,sc in fixed.items():
            v=sc.reshape(N,4,2,3)
            diff=v-fixed['interaction'].reshape(v.shape)
            data[key][name]=dict(avg=v[ids].mean((0,1)).tolist(),cells=v[ids].mean(0).tolist(),
                advantage=ci(boot(diff,ids)),shortMinusLong=ci(boot((v[:,:,1]-v[:,:,0]).mean(1),ids)))
    g=group_weights()
    for name,sc in fixed.items():
        a=sc[:,:,0].reshape(N,4,2).mean(1);dv=a[:,1]-a[:,0]
        def avg(i):return g[:,i]@dv[i]/g[:,i].sum(1).clip(min=1)
        errs[name]=ci((avg(splits['new'])-avg(splits['old']))[:,None])[0]
    # Exploratory transport. No responses from any test genus used to fit.
    change=truth[1]-truth[0]
    f=np.repeat(np.arange(len(length))%2,length)
    n0=ptr[568];rows=np.arange(len(piece))
    transfer={}
    for mode in ['zero','constant','ordinal','kernel']:
        delta=np.zeros_like(E)
        for t in range(2):
            a=np.where((rows<n0)&(f==t))[0]
            b1=np.where((rows>=n0)&(f==t))[0]
            if mode=='constant':delta[b1]=change[a].mean(0)
            if mode=='ordinal':
                for k in range(11):
                    c=a[piece[a]==k]
                    delta[b1[piece[b1]==k]]=mean(change[c])if len(c)else mean(change[a])
            if mode=='kernel':
                train0=tuple(x[a]for x in test)
                K=kernel(train0,train0,'interaction')
                coeff=la.solve(K+np.eye(len(a),dtype='f4'),change[a],assume_a='pos')
                delta[b1]=kernel(tuple(x[b1]for x in test),train0,'interaction')@coeff
        v=np.stack([summarize(delta,change),summarize(base+delta,truth[1])],1).reshape(N,4,2,3)
        if mode=='zero':ref=v
        if mode=='constant':constant=v
        if mode=='ordinal':ordinal=v
        transfer[mode]=dict(mean=v[142:].mean((0,1)).tolist(),adv=ci(boot((ref-v).mean(1),splits['new'])))
        if mode=='kernel':
            for label,control in [('vsConstant',constant),('vsOrdinal',ordinal)]:
                transfer[mode][label]=ci(boot((control-v).mean(1),splits['new']))
        print(clock(),mode,transfer[mode]['mean'],flush=True)
    np.savez(A/'input.npz',**fixed,emb=reduce(E),pred=reduce(base+E))
    save(A/'input.json',dict(groups=data,interaction=errs,transport=transfer,code=sha(Path(__file__))))
if __name__=='__main__':
    with threadpool_limits(limits=4):run()

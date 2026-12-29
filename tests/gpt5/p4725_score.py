"""Directed source and recipient effects. Statistics on pairs, never on individual tokens."""
from p4725_predict import *
pairs=read(R/'pairs.json')
ranges25=[list(range(11)),list(range(13,17))]
def weights(n):
    return np.random.default_rng(4725).multinomial(n,np.ones(n)/n,20000).astype(float)
def ci(x,y,k=9):
    return np.stack([x,*np.quantile(y,[.025/k,1-.025/k],axis=0)],-1).tolist()
def center(a):return a-a.mean(-1,keepdims=True)
def decompose(t):
    # t[... ,source H, source A, recipient, readout]
    v=[np.zeros_like(t[...,0,0,0,0])for _ in range(5)]
    for perm in itertools.permutations([0,1,2]):
        c=[1]*4
        at=lambda:t[(Ellipsis,*c)]
        for i in perm:
            z=at()
            if i==0:
                c[0]=0;h=at()
                c[:2]=[1,0];a=at()
                c[0]=0
                v[3]=v[3]+(h-z+at()-a)/12
                v[4]=v[4]+(a-z+at()-h)/12
            else:c[i+1]=0
            v[i]=v[i]+(at()-z)/6
    assert np.allclose(v[0],v[3]+v[4]) and np.allclose(sum(v[:3]),t[...,0,0,0,0]-t[...,1,1,1,1])
    return np.stack(v,-1)
def recover(y,idx,primary):
    yy=y[:,idx]
    n=len(idx)
    def square(cols):
        return (center(np.take(yy-yy[:1],cols,axis=-1))**2).sum((2,5))
    sq=np.stack([square(c)for c in ranges25],-1)
    def matrix(a):
        out=np.empty((*a.shape[:-3],2,2,2,2))
        for h,w,r in itertools.product(range(2),repeat=3):
            j={(0,0):2,(1,1):12,(0,1):15,(1,0):17}[h^r,w^r]
            out[...,h,w,r,:]=(a[...,j,r,:]-a[...,j+(2 if j==2 else 1),r,:])/a[...,1,r,:]
        return out
    def cube(sums):
        # [batch,arms,fmt,q,readout] -> [batch,fmt,arms,q,readout]
        return matrix(np.swapaxes(sums,-4,-3))
    sums=sq.sum(1)
    r=1-sums/sums[1:2]
    adv=cube(sums)
    main=adv.mean(0)
    rr=np.stack([r[:,:,:,i][:,:,i]for i in (0,1)],-1).mean(1)
    res=dict(n=n,cube=main,perFrame=adv,effects=decompose(main),R=rr)
    for name,cols in [('mixed',ranges25[0]+ranges25[1]),('four',[1,8,9,10])]:
        a=square(cols).sum(1)
        res[name]=((a[2]-a[4])/a[1]).mean(0)
    if primary:
        w=weights(n)
        vals=[]
        for b in np.array_split(w,20):
            batch=(b@sq.swapaxes(0,1).reshape(n,-1)).reshape(len(b),*sums.shape)
            vals.append(decompose(cube(batch).mean(1)))
        res['interval']=ci(res['effects'],np.concatenate(vals))
    return res
def geometry(folder,ids):
    x=np.load(folder/'trace.npy')[:,ids].astype(float)
    g,u,d,c,ag,au,gg,uu,dd,pre=np.moveaxis(x,-1,0)
    k=1-d**2/(g**2+u**2+1e-30)
    out={}
    for key,z in dict(pre=pre,post=c,loss=k,negative=c<0,g=g,u=u,d=d,gd=ag,ud=au,gg=gg,uu=uu,dd=dd).items():
        out[key]=z.mean((1,2))
    return out
def margins(x):
    i,j=np.triu_indices(x.shape[-1],1)
    return x[...,i]-x[...,j]
def flip(z,f,low=None):
    top=z.argmax(-1);pred=f.argmax(-1)
    sel=[2,3,4,5]
    change=top[sel]!=top[0];pc=pred[sel]!=pred[0]
    a=np.sort(z[0],axis=-1)
    v=np.ones_like(change)if low is None else np.broadcast_to(a[...,-1]-a[...,-2]<=low,change.shape)
    tp=int((change&pc&v).sum());fn=int((change&~pc&v).sum());fp=int((~change&pc&v).sum())
    return dict(n=int(v.sum()),actual=tp+fn,tp=tp,fp=fp,fn=fn,correctNew=int(((pred[sel]==top[sel])&pc&change&v).sum()),recall=tp/max(1,tp+fn),precision=tp/max(1,tp+fp))
def predict_score(y,idx,fore,q):
    yy=np.take(y[:12,idx][...,q,:],ranges25[q],axis=-1)
    fc={k:np.take(v[:,idx][...,q,:],ranges25[q],axis=-1)for k,v in fore.items()}
    fc['shift']=np.roll(fc['h14'],1,axis=1)
    res={};loss={}
    for k,z in fc.items():
        err=margins(z-yy)
        odd=(err[2:10:2]-err[3:10:2])/2
        l0=(err[0]**2).mean((1,2,3))
        l1=(odd**2).mean((0,2,3,4))
        loss[k]=np.stack([l0,l1],-1)
        true=np.sort(yy[0],-1);pred=np.sort(z[0],-1)
        gap=lambda x:x[...,-1]-x[...,-2]
        res[k]=dict(rmse=loss[k].mean(0)**.5,oddRmse=(odd**2).mean((1,2,3,4))**.5,accuracy=(z[0].argmax(-1)==yy[0].argmax(-1)).mean(),gapMAE=abs(gap(true)-gap(pred)).mean(),flip=flip(yy,z),low=flip(yy,z,.5),oracleStart=flip(yy,z-z[:1]+yy[:1]),oracleStep=flip(yy,yy-yy[:1]+z[:1]))
    if q==0:
        w=weights(len(idx))
        for key in ('fixed','lex','shift'):
            diff=loss[key]-loss['h14']
            res[key]['improvement']=ci(diff.mean(0),w@diff/len(idx),18)
    return res
def serialize(obj):
    if isinstance(obj,dict):return {k:serialize(v)for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [serialize(v)for v in obj]
    if isinstance(obj,(np.ndarray,np.generic)):return obj.tolist()
    return obj
def score(tag):
    d=R/tag;ds=read(R/f'{tag}.json')['records']
    y=np.load(d/'scores.npy').astype(float)
    fore=dict(np.load(d/'forecast.npz'));res={}
    for name,group,form in [('main','fresh','n'),('alias','fresh','alias'),('bridge','bridge','n'),('repeat','repeat','n')]:
        idx=[i for i,r in enumerate(ds)if r['group']==group and r['form']==form]
        res[name]=recover(y,idx,name=='main')
        res[name]['geo']=geometry(d,idx)
        if name=='main':
            res[name]['pred']=[predict_score(y,idx,fore,q)for q in (0,1)]
    write(d/'results.json',serialize(res))
    a=res['main']
    print(tag,'effects',np.round(a['interval'],3),'U-G',a['R'][4]-a['R'][2])
    print('pred',a['pred'][0]['h14'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)



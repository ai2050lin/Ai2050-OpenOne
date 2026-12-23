"""Analyze direction, template and genus, separating logit error from signed path response."""
from p4577_base import *
ii={k:j for j,k in enumerate(ARMS)}
contrast=[('V','K'),('V','rollV'),('KV','self'),('newline','rest'),('span','KV'),('V','A'),
          ('span','late'),('KV','V'),('QKV','KV'),('AV','KV'),('rest','final'),('prior','last'),('QK','K')]
def scores(f):return np.load(D77/f'score_{f}.npy').astype('f8')
def evaluate(y,i):
    # Shape [580,4,2,18,11], clean recovery first; target in each case is opposite stream.
    base=y[:,:,:,:1];goal=base[:,:,::-1]
    total=goal-base
    move=y-base
    d=mse(total)
    residual=mse(y-goal)
    delta=d-residual
    proj=(move*total).mean(-1)
    amp=mse(move)
    def estimate(a,b):
        u,v=boot(a,i),boot(b,i)
        return u/np.repeat(v.clip(min=1.e-15),u.shape[1]//v.shape[1],axis=1)
    def rows(a):return np.array(ci(a))
    def stats(num,den):
        # report both directions separately
        return rows(estimate(num,den)).reshape(2,-1,3)
    g=stats(mean4(delta),mean4(d))
    mass=stats(mean4(amp),mean4(d))
    p=stats(mean4(proj),mean4(d))
    target=y.argmax(-1)
    # Include first-index ties for compatibility and report separate ties.
    hits=(target==gold[:,None,None,None])
    data={}
    for j,name in enumerate(ARMS):
        data[name]=[dict(g=g[k,j].tolist(),proj=p[k,j].tolist(),power=mass[k,j].tolist(),
          hit=int(hits[i,:,k,j].sum()),flip=int((target[i,:,k,j]!=target[i,:,k,0]).sum()),
          target=int((target[i,:,k,j]==target[i,:,1-k,0]).sum()))for k in (0,1)]
    vals=np.stack([delta[...,ii[a]]-delta[...,ii[b]]for a,b in contrast],-1)
    pairs=stats(mean4(vals),mean4(d))
    bycell=rows(boot(vals,i).reshape(4001,4,2,len(contrast)).reshape(4001,-1)/
           np.repeat(boot(d,i),len(contrast),axis=1).clip(min=1.e-20)).reshape(4,2,len(contrast),3)
    simple={}
    def op(s):return move[:,:,:,ii[s]]
    # All numerator/denominator are squared vector norms; do not add gains.
    for name,l,r,b0 in [('KV_K+V','KV',['K','V'],None),('KV_V','KV',['V'],None),('KV_K','KV',['K'],None),
      ('QKV_first','QKV',['Q','K','V'],None),('QKV_pair','QKV',['QK','KV'],'K'),
      ('AV_A+V','AV',['A','V'],None),('span_KV+late','span',['KV','late'],None),
      ('KV_splitQuery','KV',['newline','rest'],None),('KV_splitSource','KV',['prior','last'],None),
      ('KV_newline','KV',['newline'],None),('KV_rest','KV',['rest'],None)]:
        z=sum(op(u) for u in r)-(op(b0)if b0 else 0)
        loss=mse(op(l)-z);ref=mse(op(l))
        simple[name]=ci(estimate(mean4(ref-loss),mean4(ref)))
    return dict(arms=data,contrast={a+'-'+b:pairs[:,k].tolist()for k,(a,b)in enumerate(contrast)},
         cells=bycell.tolist(),laws=simple,total=float(mean4(d)[i].mean()),
         cellG=(delta[i].sum(0)/d[i].sum(0)).tolist())
def mean4(a):return a.mean(1)
def analyze(f):
    ensure()
    s=scores(f);y=center11(s).reshape(N,4,2,len(ARMS),11)
    err=mse(y-y[:,:,::-1,:1]);results={}
    for name,i in splits.items():
        info=evaluate(y,i)
        baseline=s.reshape(N,4,2,len(ARMS),11)[i,:,:,0]
        info['ties']=((baseline==baseline.max(-1,keepdims=True)).sum(-1)>1).sum((0,1)).tolist()
        info['classes']=np.bincount(gold[i],minlength=11).tolist()
        info['baseline']=np.stack([(baseline[:,:,k].argmax(-1)==gold[i,None]).sum(0)for k in (0,1)]).tolist()
        results[name]=info
        for d in [0,1]:
            print(f,name,d,'g',np.round([info['arms'][arm][d]['g'][0]for arm in ARMS],4),flush=True)
    chains={}
    for l in [8,11,15,19,27,39]:
        z=np.load(D77/f'chain_{f}_{l}.npy').reshape(N,4,2,18,7)
        chains[l]={}
        for key,i in splits.items():
            e=z[i].astype(float).sum((0,1))
            chains[l][key]=dict(byPos=(1-e/e[:,:1].clip(min=1.e-20)).tolist(),
                                 all=(1-e.sum(-1)/e[:,:1].sum(-1)).tolist())
    out=dict(groups=results,order=ARMS,pairs=contrast,chains=chains,code=sha(Path(__file__)))
    save(A/f'paths{f}.json',out)
    np.save(A/f'loss{f}.npy',err)
def writes(f):
    records=np.stack([np.load(D77/f'wo_{f}_{l}.npy') for l in range(8,20)],axis=1)
    mass=records[:,:,:,:2]
    gram=records[:,:,:,2:].reshape(N,4,12,7,3,3).astype(float)
    # E to F: terms S=(A_F-A_E)V_E, T=A_E(V_F-V_E), U=deltaA deltaV.
    # F to E: -S-U, -T-U, U. Symmetric attribution uses half of U for each.
    m=np.array([[1,0,.5],[0,1,.5],[1,1,1],[0,0,1]])
    sym=m@gram@m.T
    den=sym[...,2,2]
    num=sym[...,0,2]
    inter=sym[...,3,3]
    rpt={}
    for key,i in splits.items():
        g=gram[i].sum((0,1))
        div=den[i].sum((0,1))
        total=div.sum()
        sv=num[i].sum((0,1))
        q=ci(boot(num.sum((1,2,3)),i)/boot(den.sum((1,2,3)),i))[0]
        m0=mass.reshape(N,4,12,7,2)[i].mean((0,1))
        rpt[key]=dict(selection=q,interaction=float(inter[i].sum()/total),
          byBlock=(sv.sum(1)/div.sum(1)).tolist(),byQuery=(sv.sum(0)/div.sum(0)).tolist(),
          weight=(div/total).tolist(),mass=m0.tolist(),gram=g.tolist())
        print(f,key,'selection',q,'interactionEnergy',rpt[key]['interaction'],flush=True)
    save(A/f'write{f}.json',rpt)
def crossing():
    a,b1=[np.load(A/f'loss{f}.npy').mean(1)for f in (0,1)]
    result={}
    for group,i in splits.items():
        def g(x):
            t=boot(x,i).reshape(4001,2,len(ARMS))
            return 1-t/t[:,:,:1]
        diff=g(b1)-g(a)
        result[group]={k:ci(diff[:,:,j])for j,k in enumerate(ARMS)}
    save(A/'paths_diff.json',result)
if __name__=='__main__':
    with threadpool_limits(limits=4):
        f=int(sys.argv[-1])
        analyze(f);writes(f)
        if f==1:crossing()

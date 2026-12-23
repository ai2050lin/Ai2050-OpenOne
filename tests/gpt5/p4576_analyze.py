"""P4576, CPU. All template cells kept separately, no fitting on new responses."""
from p4576_panel import *
from p4575_positions import *
D76=R/'causal1/local'
A76=R/'analysis'
doc=jsonread(D76.parent/'offline_plan.json')
sel=doc['design']['selection']
plants=sel['plants']
N=len(plants);n=N*4
fam=np.array([v['family']for v in plants])
gen76=np.array([v['genus']for v in plants])
length=np.array([r['pos'][6]-7 for r in sel['rows']])
def load76(name):
    return (np.load(D76/(name+'.npy'),mmap_mode='r').astype('u4')<<16).view('f4')
def mse(x):return np.mean(x.astype('f8')**2,axis=-1)
def bs(a,group=fam):
    return boot75(a,group)
def gain(base,loss):
    v=np.stack([base,loss],-1).reshape(N,-1,2)
    groups=np.unique(fam)
    weights=np.random.default_rng(4576).multinomial(len(groups),np.full(len(groups),1/len(groups)),4000)
    tot=np.einsum('ij,jkl->ikl',weights,np.stack([v[fam==g].sum(0)for g in groups]))
    def g(t):return 1-t[...,1]/np.maximum(t[...,0],1e-30)
    return np.column_stack([g(v.sum(0)),*np.quantile(g(tot),[.025,.975],axis=0)]).tolist()
def kernels():
    check_write(A76,256*2**20);A76.mkdir(exist_ok=True,parents=True)
    # Fit to exact P4575 training set. Select additive control on the earlier validation panel only.
    end=start[1336];ix=np.flatnonzero((owner<1336)&(owner%2==0));jx=ix+lens[owner[ix]]
    total=len(ix);x=field('state',0,0);h=field('state',7,-1)-x
    y=.5*(h[ix]+h[jx]);z=h[end:]
    E=norm(np.concatenate([x[ix],x[end:]]));p=np.r_[loc[ix],loc[end:]]
    def context(w,p,d):
        c=np.zeros_like(w)
        for i in range(1,11):
            j=np.flatnonzero(p>=i)
            c[j]+=w[j-i]*d**(i-1)
        return norm(c)
    a=E@E[:total].T
    offset=1+(p[:,None]==p[None,:total]).astype('f4')/16
    def history(d):
        c=context(E,p,d)
        return c,c@c[:total].T
    c,b0=history(.65)
    def combine(mode,a,b0,p0,off):
        wt=1 if mode=='own' else .5 if mode in ('uniform','interaction') else float(mode)
        s=a*wt+off+(1-wt)*((p0[:,None]==0)&(p[None,:total]==0)).astype('f4')
        return s+(.25*(b0+a*b0) if mode=='interaction' else (1-wt)*b0)
    def fit(mode,hist):
        k=combine(mode,a,hist,p,offset)
        alpha=la.solve(k[:total]+np.eye(total,dtype='f4'),y,assume_a='pos',check_finite=False)
        score=mse(np.add.reduceat(k[total:]@alpha-z,start[1336:]-end,axis=0)).mean()
        print(clock(),'validation',mode,score,flush=True)
        return alpha,float(score)
    models={};val={}
    for mode in ['0.25','0.5','0.75','own','interaction','uniform']:
        models[mode],val[mode]=fit(mode,b0 if mode!='uniform'else history(1)[1])
    best=min(['0.25','0.5','0.75'],key=val.get)
    need(abs(val['interaction']-3.55945539)<.0001,'frozen law')
    save(A76/'validation.json',dict(best=best,mse=val))
    pos=np.arange(11)[None,:]<length[:,None];q=np.where(pos)[1]
    st=np.r_[0,length.cumsum()[:-1]]
    x=load76('name0')[pos];truth=load76('name7')[pos]-x
    # Embeddings and history are identical across paired frames. Evaluate predictions once.
    idx=np.repeat(np.arange(n)%2==0,length)
    xt=norm(x[idx]);qt=q[idx];test=xt@E[:total].T
    off=1+(qt[:,None]==p[None,:total]).astype('f4')/16
    desc={};scores={};each=[]
    def demean(v):
        t=v.reshape(N,4,-1).copy()
        for g in set(gen76):
            mask=gen76==g;t[mask]-=t[mask].mean(0)
        return t.reshape(n,-1)
    for name,mode in [('own','own'),('uniform','uniform'),('recent','0.5'),('weighted',best),('interaction','interaction')]:
        d=1 if mode=='uniform' else .65
        ct=context(xt,qt,d)
        pred=combine(mode,test,ct@(c if d!=1 else history(1)[0])[:total].T,qt,off)@models[mode]
        err=np.empty_like(x);err[idx]=pred;err[~idx]=pred;err-=truth
        delta=np.add.reduceat(err,st,0)
        sc=np.stack([mse(delta),mse(demean(delta)),np.add.reduceat(mse(err),st)/length],1)
        desc[name]=dict(means=sc.mean(0).tolist(),cells=sc.reshape(N,4,3).mean(0).tolist())
        scores[name]=sc;each.append(sc)
        print(clock(),name,desc[name]['means'],flush=True)
    for name in desc:
        desc[name]['advantage']=bs(scores[name]-scores['interaction'])
    save(A76/'kernel.json',dict(best=best,summary=desc))
    np.save(A76/'mse.npy',np.stack(each,1))
def edges():
    match=np.array([a['genus']==plants[i^1]['genus']and a['gold']==plants[i^1]['gold'] for i,a in enumerate(plants)])
    strict=np.array([match[i] and all(len(k)==len(v) and not(set(x)&(set(k)|set(v))) for x,k,v in zip(a['token'],a['token'][::-1],plants[i^1]['token'][::-1])) for i,a in enumerate(plants)])
    levels=[]
    for l in range(8):
        state=load76('edge'+str(l))
        if l==7:need(np.array_equal(state[:,0],load76('name7')[np.arange(n),length-1]),'endpoint')
        v=mse(state[:,1:]-state[:,:1])
        # Actual change in response to a distance shift while holding V donor fixed.
        levels.append(np.column_stack([v,mse(state[:,4]-state[:,3]),mse(state[:,6]-state[:,5])]))
    data=np.stack(levels,1)
    report={}
    for tag,ok in [('all',match|True),('matched',match),('strict',strict)]:
        v=data.reshape(N,4,8,8)[ok,:,-1]
        both=np.stack([v[:,:,1],v[:,:,6],v[:,:,7],v[:,:,4]-v[:,:,2],v[:,:,5]-v[:,:,3],
            v[:,:,5]-v[:,:,3]-v[:,:,4]+v[:,:,2]],2)
        report[tag]=dict(count=int(ok.sum()),families=len(set(fam[ok])),means=v.mean((0,1)).tolist(),contrasts=bs(both,fam[ok]))
        print(tag,report[tag]['count'],report[tag]['means'],flush=True)
    save(A76/'edges.json',report)
    np.savez(A76/'edges.npz',data=data,match=match,strict=strict)
if __name__=='__main__':
    with threadpool_limits(limits=4):
        kernels();edges()

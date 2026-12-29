"""Descriptive checks supplementary to preregistered comparisons. All units grouped by topic."""
from p4755_geometry import *
def details(k):
    d=R/k;data=read(R/(k+'_score.json'))
    def modes(x):
        z=x[:E].reshape(32,2,2,2,2,2,-1)
        diff=(z[...,0,:]-z[...,1,:]).astype(float)
        even=(diff[...,0,:]+diff[...,1,:])/2
        odd=(diff[...,0,:]-diff[...,1,:])/2
        item=(even[:,0]-even[:,1])/2
        total=np.square(diff).sum()/2
        if total<1e-15:return None
        en=lambda u:float((u*u).sum()/total)
        assert abs(en(even)+en(odd)-1)<1e-6
        return dict(even=en(even),odd=en(odd),wordByRole=2*en(item),sameTheme=ci((unit(even[:,0])*unit(even[:,1])).sum(-1)))
    stages={}
    for j in read(d/'audit.json')['points']:
        u=np.load(d/f'h{j}.npy',mmap_mode='r')
        stages[str(j)]=dict(noun=modes(u[0]),end=modes(u[3]))
    z=np.load(d/'routed.npy',mmap_mode='r')
    for j in range(5):stages[ARMS[j]]=modes(z[j])
    gl=np.load(d/'gloss.npz')
    co=np.load(d/'continued.npz')
    v=aggregate(gl['lp'][0].astype(float),gl['mask'])
    whole=aggregate(co['lp'].astype(float),co['mask'])
    val=(v[:E]-v[N:N+E])*(1-2*(np.arange(E)%2))
    # Score when correct topic occurs early vs late, independent of word order bias.
    a=val.reshape(32,2,2,2,2,2)
    ok=a>0
    loc=np.indices(a.shape)[4]==np.indices(a.shape)[5]
    v2=(whole[:,:256]-whole[:,256:])*(1-2*(BASE%2))
    q=v2.reshape(len(FULL),32,2,2,2)
    contrast=q.mean(-1)
    win=(q>0).all(-1)
    shock={}
    for j,b in enumerate(FULL):
        da=contrast[j]-contrast[0]
        shock[ARMS[b]]=dict(paired=int(win[j].sum()),loss=int((win[0]&~win[j]).sum()),gain=int((~win[0]&win[j]).sum()),
            roleSignal=ci(contrast[j]),pairedDist=ci(abs(da)),error=ci(abs(v2[j]-v2[0])),
            interactionVsAB=ci(abs(contrast[3]-contrast[0])-abs(da)))
    p=np.load(d/'prediction.npz');pred=p['pred'][4].astype(float);target=p['oracle'].astype(float)
    means={}
    for name,idx in [('sense',np.arange(E)),('attr',np.arange(E,N))]:
        t=target[idx];r=pred[idx];s=p['pred'][5,idx]
        def alignment(v,w):return ci((unit(v)*unit(w)).sum(-1))
        def sub(v):
            u=v.reshape(32,-1,256)
            return (u-u.mean(0)).reshape(v.shape)
        means[name]=dict(raw=alignment(t,r),off=alignment(t,s),residual=alignment(sub(t),sub(r)),
             energyRatio=float(np.linalg.norm(r)/np.linalg.norm(t)),errorReduction=float(1-((t-r)**2).sum()/(t*t).sum()))
    out=dict(stages=stages,early=int(ok[loc].sum()),late=int(ok[~loc].sum()),arms=shock,teachers=means,
        stable=(ok.all((2,3,4,5))).tolist(),sameWordRole=(a.mean(-1)>0).tolist(),meanPairContrast=ci(a.mean(-1)))
    write(R/(k+'_detail.json'),out)
    print(k,out['early'],out['late'],[(n,shock[n]['paired'])for n in ['clean','AB','joint256']])
    return out
if __name__=='__main__':
    res={k:details(k)for k in sys.argv[1:]or MODELS}
    if len(res)==3:
        items={k:read(R/(k+'_score.json'))for k in res}
        result={}
        for test in ['natural','sumNatural']:
            def matched(key):return np.logical_and.reduce([s[test][key]for s in items.values()])
            qual=matched('qualified').reshape(32,2,2);four=matched('groups')
            result[test]=dict(qualified=int(qual.sum()),four=int(four.sum()),both=int((qual.all(1)&four).sum()),
                qids=np.argwhere(qual).tolist(),fids=np.argwhere(four).tolist())
        result['stableWords']=np.argwhere(np.logical_and.reduce([s['stable']for s in res.values()])).tolist()
        result['pairedContrast']=int(np.logical_and.reduce([s['sameWordRole']for s in res.values()]).sum())
        write(R/'joint.json',result);print(result)

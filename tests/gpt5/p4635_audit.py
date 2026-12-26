from p4635_score import *
def audit():
    check_write(J,1<<30)
    starts=[];results={}
    for k in ['path1','early1','grad1','fit1','grad2','test1','routes1']:
        stage=done(k);plan=read(stage/'plan.json')
        lines=(stage/'progress.log').read_text('utf8').splitlines()
        assert 'complete' in lines[-1]
        starts.append(plan['start']);results[k]=lines[-1]
    assert starts==sorted(starts)
    doc=read(J/'design.json')
    train,ix=[read(J/'lock.json')[k] for k in ['train','test']]
    assert not set(train)&set(ix) and sorted(train+ix)==list(range(484))
    rr=[doc['rows'][i] for i in ix];n=len(rr)
    assert set(o['group'] for o in rr).isdisjoint({doc['rows'][i]['group']for i in train})
    y=np.load(J/'test1/y.npy').astype(float);route=np.load(J/'routes1/y.npy').astype(float)
    assert abs(y[[0,5,6]]-route[:3]).max()<.002
    ind=read(J/'test1/audit.json')['arms']
    pred=np.load(J/'forecast.npz')
    comp=read(J/'summary.json')
    Y=gauge(y);h=Y[5:7].T-Y[0,:,None];est=pred['gradJet'][ix,4:];mu=gauge(pred['mean'][ix,5:7])
    ids=np.array([o['id']for o in rr]);f=np.array([o['group']for o in rr]);gold=np.array([o['gold']for o in rr])
    def unit(z,mask):
        return np.array([np.mean([np.mean(z[ids==i])for i in set(ids[mask&(f==u)])])for u in sorted(set(f[mask]))])
    mask=np.ones(n,dtype=bool)
    g=1-unit((h-est)**2,mask).mean()/unit((h-mu)**2,mask).mean()
    assert abs(g-comp['methods']['gradJet']['gain'][0])<1e-8
    out=dict(log=results,checked=float(g),examples=[],byColor={},method={})
    z=y[5:7].transpose(1,0,2);old=y[0].argmax(-1);new=z.argmax(-1)
    for c in np.unique(gold):
        m=gold==c
        out['byColor'][hues[c]]=dict(n=int(m.sum()),species=len(set(ids[m])),correct=int((old[m]==c).sum()),switch=int((old[m,None]!=new[m]).sum()),post=int((new[m]==c).sum()),rmse=float(np.sqrt(np.mean((h[m]-est[m])**2))))
    for i,r in enumerate(rr):
        if r['genus']=='Achillea':
            out['examples'].append(dict(name=r['name'],gap=Y[:,i].tolist(),arms=ind,pred=est[i].tolist(),tops=[hues[v]for v in y[:,i].argmax(-1)],K_V=gauge(route[:,i]).tolist()))
    keep=ids!='ACCL3'
    out['noSelf']=1-unit((h-est)**2,keep).mean()/unit((h-mu)**2,keep).mean()
    j=np.load(J/'decomp.npz')
    assert abs(j['terms'].sum(0)-(h-est)).max()<1e-5
    for k in ['gradJet','gradLocal','cal','mix','mean','length','char','x0','x8','x14','local','jet']:
        v=pred[k][ix]
        dh=v[:,4:]if v.ndim==2 else gauge(v[:,5:7])
        def paired(x):
            a,b=x.T
            return np.stack([(a+b)*.5,(a-b)*.5],1)
        def gain(v,baseline):return float(1-unit(v*v,mask).mean()/unit(baseline*baseline,mask).mean())
        out['method'][k]=[gain(paired(h-dh)[:,c],paired(h-mu)[:,c])for c in [0,1]]
    # Exact gradient split by K and V: energy is descriptive, no normalization to shares.
    v=np.load(J/'grad2/split.npy')
    out['bands']={}
    for a,b in [(14,20),(20,26),(26,32),(32,40)]:
        sums=v[a-14:b-14].sum(0)
        K,U,S=(unit(sums[:,i],mask).mean() for i in range(3))
        out['bands'][str(a)]=[float(z)for z in [K,U,S,S-K-U]]
    out['sums']=[float(sum(z[i]for z in out['bands'].values()))for i in range(4)]
    p=np.load(J/'path1/raw.npz')
    yc=gauge(p['truth'][:2].astype(float))
    jd=gauge(p['jets'][1].astype(float))
    raw=yc[1]-yc[0]
    out['pathWin']=int(np.sum(abs(raw-jd[2:].mean(0))<abs(raw-jd[0])))
    write(J/'verify.json',out)
if __name__=='__main__':audit()

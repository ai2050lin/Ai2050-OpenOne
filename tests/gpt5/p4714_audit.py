"""Recompute separately in all 55 pairwise differences and solve the primal intercept system."""
from p4714_score import *
def audit(tag,base=R):
    f=base/tag[0];z=read(base/(tag+'_summary.json'))
    assert read(f/'plan.json')['seal']==sha(base/'seal.json')
    old.verify(R/'seal.json')
    d=read(base/f'{tag}.json');gs=read(base/'groups.json')
    confirm=base!=R
    if confirm:
        from p4714_disjoint import get,prepare
        old.verify(base/'seal.json')
        assert gs==prepare() and d==get(tag,gs)
        assert sha(f/'train.npz')==sha(R/tag[0]/'train.npz')
    else:assert d==panel14(tag,gs)
    for pool in ['done','forecast']:
        for file,digest in read(f/(pool+'.json')).items():assert sha(f/file)==digest
    run=read(f/'audit.json')
    assert set(run)=={'naturalHS','randomLength','replay','back'}.union({'mean','kernel'} if confirm else set()) and max(run.values())<.005
    log=(f/'progress.log').read_text('utf8')
    assert log.index('forecasts sealed')<log.index('test B14')<log.index('controls B0')<log.index('complete')
    assert (R/'secondary.md').stat().st_mtime_ns<(f/'forecast.json').stat().st_mtime_ns<(f/'test.npz').stat().st_mtime_ns
    tr,tst,p,c=[dict(np.load(f/(key+'.npz'))) for key in ['train','test','forecast','control']]
    assert all(np.isfinite(v).all() for b in (tr,tst,p,c) for v in b.values())
    assert c['single'].shape==(NT*4,11)
    if confirm:
        assert c['name'].shape==(NT*8,2)
        d['bridge']=[]
    else:assert c['name'].shape==(NT*48,2) and c['bridge'].shape==(NT*24,11)
    assert len({x for g in gs for x in g['names']})==2*len(gs)
    assert len(set(tuple(row['ids'])for row in d['main']+d['bridge']))==len(d['main'])+len(d['bridge'])
    info={}
    def chk(key,a,b,lim=1e-6):
        e=float(np.max(np.abs(np.asarray(a)-b)/(1+np.abs(b))))
        assert e<lim,(key,e)
        info[key]=e
    mult=8 if confirm else 24
    for i,row in enumerate(d['main']):
        bits=(row['assignment'],row['ref'],row['other'])
        assert row['target']==sum(bits)%2 and row['g']==i//mult and row['hint']==i%mult//8
        assert row['target']!=d['main'][i^1]['target']
        if i%mult<8:
            k=(i//mult^1)*mult+i%8
            assert all(row[x]==d['main'][k][x]for x in ('assignment','ref','other','hint','frame','symbols'))
        if i>=NF*mult:
            assert d['name'][i-NF*mult]['text'].split(' The selected')[0]==row['text'].split(' What color')[0]
    for i,row in enumerate(d['bridge']):
        assert row['target']==d['name'][NT*24+i]['target']
    if not confirm:chk('base',c['native'].reshape(NT,3,8,11)[:,0],tst['000'].reshape(NT,8,11))
    for n,y in [(NF,tr),(NT,tst)]:
        assert y['traj'].shape==(n*8,12,len(arms)) and y['delta'].shape==(n*8,12,5)
        for k in arms:assert y[k].shape==(n*8,11)
        chk('back'+str(n),y['back'],y['000'],.005)
    i,j=np.triu_indices(11,1)
    def pairs(v):return v[...,i].astype(float)-v[...,j]
    def project(y):
        a,b,g,d0,e,f0,u,v=[pairs(y[f'{i:03b}'])for i in range(8)]
        return np.stack([v-a,e-a,g-a,b-a,u-e-g+a,(v-u)-(f0-e)-(d0-g)+(b-a),
             v-e-g-b+2*a,pairs(y['bothFree'])-a,pairs(y['bothFree'])-u,pairs(y['peer'])-pairs(y['mid']),
             pairs(y['early'])-a],1).reshape(-1,8,11,55)
    X,Y=project(tr),project(tst)
    chk('trainMean',pairs(p['avg'])[0],X.mean(0))
    for m,k in enumerate([p['G0'][0],p['G0'][1],p['G8'][1],p['G14'][1]]):
        P0=pairs(p['pred'][m])
        checkp=[]
        for op in range(8):
            A=np.ones((NF+1,NF+1));A[:-1,:-1]=k[op,:,:NF]+np.eye(NF)*.08;A[-1,-1]=0
            rhs=np.vstack([X[:,op].reshape(NF,-1),np.zeros((1,11*55))])
            B=np.column_stack([k[op,:,NF:].T,np.ones(NT)])
            checkp.append(B@np.linalg.solve(A,rhs))
        chk('refit'+str(m),np.stack(checkp,1).reshape(P0.shape),P0,2e-5)
        for l,lab in enumerate(read(f/'labels.json')['measures']):
            a=Y[:,:,l];b=P0[:,:,l]
            def sq(z):return (z*z).sum()
            r=1-sq((a-b)-(a-b).mean(0))/sq(a-a.mean(0))
            chk(str(m)+'_'+lab,r,z['predict'][lab][read(f/'labels.json')['methods'][m]]['R'][0])
    def E(a):return (a**2).sum()
    for lab,k in [('add',6),('pair',5)]:chk(lab,1-E(Y[:,:,k])/E(Y[:,:,0]),z['causal']['all'][lab][0])
    for k in ('back','noise','peer'):
        chk(k,1-E(pairs(tst[k])-pairs(tst['000']))/E(pairs(tst['mid'])-pairs(tst['000'])),z['causal']['all'][k][0])
    chk('triangle',np.stack([pairs(v)for v in effects(tst).values()],1).reshape(Y.shape),Y)
    print(tag,len(info),'checks',max(info.values()),run)
    write(base/(tag+'_audit.json'),dict(checks=info,runtime=run))
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:audit(tag)

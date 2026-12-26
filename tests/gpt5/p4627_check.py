from p4627_atlas import *
def equal(x,y):
    assert np.allclose(x,y,rtol=1e-5,atol=2e-7),(x,y)
def check_cause(tag,d):
    v=verify27(tag)
    results=read(U/(tag+'-effects.json'))
    info=read(v/'audit.json')
    assert info['design']==sha(U/'arms.md')
    rows=mainrows(d);y=np.load(v/'y.npy').astype(float)
    assert y.shape==(22,len(info['ix']),13)
    phase=tag.startswith('test')
    check={}
    for k,attr in enumerate(['flower','leaf','order']):
        sg=defaultdict(list);sgorder=[defaultdict(list),defaultdict(list)]
        for j in range(0,len(info['ix']),2):
            a,b=[rows[i]for i in info['ix'][j:j+2]]
            assert a['side']==0 and b['side']==1 and a['pair']==b['pair']
            assert a['frame']==b['frame']==int(phase)
            if a['k']!=k:continue
            sl=slice(11,13)if k==2 else slice(0,11)
            m=y[:,j,sl]-y[:,j+1,sl];delta=m-m.mean(1)[:,None]
            sg[a['pair']].append(delta)
            sgorder[a['pre']][a['pair']].append(delta)
        u=np.stack(list(sg.values()))
        effect=results[attr]
        var=(u[:,:,0]**2).mean()
        equal(effect['variance'][0],var)
        sq=((u-u[:,:,0:1])**2).mean((1,3))
        equal(np.sqrt(sq.mean(0)[:16]/var),[a['rms']for a in effect['masks']])
        equal(effect['rescue']['alias']['full'][0],1-sq[:,17].mean()/sq[:,3].mean())
        c=((u[:,:,[6,7]]-u[:,:,[4,5]])**2-(u[:,:,[2,3]]-u[:,:,[0,1]])**2).mean((1,2,3))
        equal(effect['Wdiff'][0],c.mean())
        def rel(sg):
            a=np.stack(list(sg.values()))
            var=(a[:,:,0]**2).mean()
            return [float(np.sqrt(np.mean((a[:,:,m]-a[:,:,0])**2)/var))for m in range(16)]
        # Positive values favor restoring that path given all others disabled.
        restore=1-sq[:,[6,5,3]].mean(0)/sq[:,7].mean()
        check[attr]=dict(restore=restore.tolist(),pre=rel(sgorder[1]),post=rel(sgorder[0]),r_gt_ew=int((sq[:,4]>sq[:,3]).sum()),n=len(u),per_group=sq.tolist())
    return check
def main():
    check_write(U,1<<28)
    d=read(U/'design.json')
    rr=mainrows(d)
    ss=read(U/'seal.json')
    for k,v in ss.items():
        if 'model-' not in k:assert sha(ROOT/k)==v
    for stage in ('pilot1','atlas1'):verify27(stage)
    for path,v in read(U/'locked.json').items():assert sha(U/path)==v
    assert read(U/'test2/plan.json')['start']>read(U/'fit1/plan.json')['start']
    for tag,source in [('fit1','fit_source.txt'),('test1','test1_source.txt'),('test2',None)]:
        fn=U/source if source else Path(__file__).with_name('p4627_cause.py')
        assert sha(fn)==read(U/tag/'plan.json')['p27']['p4627_cause.py']
    atlas=read(U/'atlas.json');z=np.load(U/'atlas1/scores.npy')
    assert len(rr)+13==len(z)
    exposure=defaultdict(list)
    for i,a in enumerate(rr):
        if i%2==0:
            assert len(rr[i+1]['ids'])==len(a['ids'])
        if not a['pre']:
            if i%6<4:assert rr[i+2]['ids'][:-8]==a['ids'][:-8]
        if a['truth']is None:continue
        k=a['k']
        vals=z[i,11:] if k==2 else z[i,:11]
        exposure[k,d['pairs'][a['pair']]['panel']].append(int(vals.argmax()==a['truth']))
    for (k,panel),v in exposure.items():
        m=atlas['facts'][['flower','leaf','order'][k]][panel]
        assert m['n']==len(v) and m['hits']==sum(v)
    dev={d['pairs'][j]['group']for j in range(2,16)}
    test={d['pairs'][j]['group']for j in range(16,40)}
    assert not dev&test
    for p in d['pairs'][:40]:
        for o in p['objects']:assert len(o['names'])==2
    for j in range(0,len(rr),24):
        z0=rr[j:j+24]
        assert all(a['pre']==(t0//6)%2 and a['frame']==t0//12 and a['k']==(t0//2)%3 for t0,a in enumerate(z0))
    out={tag:check_cause(tag,d)for tag in ['fit1','test2']}
    # Predictive gains separately recomputed using the signed contrasts per original row
    y=np.load(U/'test2/y.npy').astype(float)
    labs=np.array([[11,12]if rr[i]['k']==2 else [1,9]for i in read(U/'test2/audit.json')['ix']])
    s0=np.take_along_axis(y[:8],np.broadcast_to(labs,(8,*labs.shape)),axis=2)
    gap=(s0[:,:,0]-s0[:,:,1]).reshape(8,24,2,2,3,2)
    gap=(gap-gap[0]).transpose(1,2,3,4,0,5)
    target=gap[...,0]-gap[...,1]
    for k,v in np.load(U/'forecast.npz').items():
        for name,Q0 in [('same',v),('alias',np.flip(v,axis=1))]:
            g=1-np.square(target-Q0).sum()/np.square(target).sum()
            equal(g,read(U/'test2-effects.json')['forecast'][k][name]['net'][0])
    write(U/'check.json',out)
    print('Independent row checks passed',len(rr),len(test))
if __name__=='__main__':main()

"""Local recheck from raw absolute scores and layerwise state residuals."""
from p4578_stats import *
def verify():
    idx=jsonread(D/'index.json')
    need(idx['state']=='completed' and meta['offline'] and not meta['receipt'] and meta['snapshot']==ix['snapshot'],'runtime')
    for f,h in idx['files'].items():check(D/f,h)
    for f,h in meta['code'].items():check(Path(__file__).with_name(f),h)
    check(D.parent/'offline_plan.json',jsonread(OUT78/'scope.json')['source'])
    check(OUT78/'scope.json',jsonread(OUT78/'bridge_scope.json')['parent'])
    p=jsonread(OUT78/'ahead.json')
    check(Path(__file__).with_name('p4578_forecast.py'),p['code'])
    for f in (0,1):
        data=jsonread(OUT78/f'effects{f}.json')
        check(D/f'score_{f}.npy',data['score'])
        check(Path(__file__).with_name('p4578_stats.py'),data['code'])
        v=get(f)
        prev=np.load(D77/f'score_{f}.npy')
        need(np.array_equal(v[:,[0,2],0],prev[:,:,0]) and np.array_equal(v[:,[0,2],7],prev[:,:,2]),'P4577')
        need(np.array_equal(v[:,2,8],v[:,4,7]) and np.array_equal(v[:,[0,2],0],v[:,[1,3],0]),'controls')
        for layer in [13,19,25,31,39]:
            r=np.load(D/f'trace_{f}_{layer}.npy')
            need(np.isfinite(r).all() and (r>=0).all() and not r[:,:,0,:,0].any(),'trace')
            if layer==13:
                for k in range(8):
                    for j,m in enumerate([1,4,4,2,4,4,4]):
                        need(np.array_equal(r[:,:,k,j],r[:,:,7 if k&m else 0,j]),'B13 local')
            if layer==19:
                h=(np.load(D/f'hs20_{f}.npy').astype('u4')<<16).view('f4')
                need(np.allclose(mse(h[:,0]-h[:,1]),r[:,0,0,:,1],rtol=2.e-6),'hs20')
                del h
            if layer in [25,31]:
                maskid=1 if layer==25 else 3
                for j in [0,2,4]:
                    for k in range(8):need(np.array_equal(r[:,j,k],r[:,j,k&maskid]),'future')
            if layer>=25:need(np.array_equal(r[:,2,8],r[:,4,7]),'hard')
        with (OUT78/f'items{f}.csv').open(encoding='utf-8-sig')as o:csvrows=list(csv.reader(o))[1:]
        v[:,4,:8]=v[:,4,7::-1].copy()
        need(len(csvrows)==2320 and np.array_equal(np.array([a[5:]for a in csvrows],int),v.argmax(-1).reshape(2320,-1)),'rows')
        for group,ids in splits.items():
            t=data['groups'][group]['metrics']
            raw=v.reshape(580,4,5,9,11)[ids].reshape(-1,5,9,11)
            need(abs(sum(t['W.'+s][0] for s in abc[1:]+[x+'S'for x in ['']+abc[1:]])-1)<1.e-9,'Walsh')
            for j,key in enumerate(names):
                goal=raw[:,2 if j<2 else 0,0] if j<4 else raw[:,4,7]
                z=(raw[:,j]-goal[:,None]).var(-1).sum(0)
                tags=(nwr if j in (1,3)else abc)+[['off','B12','off','B12','B14'][j]]
                need(np.allclose(1-z/z[0],[t[key+'.'+tag][0] for tag in tags],atol=1.e-10),'gain')
                dy=raw[:,j,:8]-raw[:,j,:1]
                err=sum(dy[:,u]for u in (1,2,4))-dy[:,7]
                need(abs(1-err.var(-1).sum()/dy[:,7].var(-1).sum()-t[key+'.model.sum'][0])<1.e-10,'additive prediction')

        for src in (0,1):
            q=jsonread(OUT78/f'bridge{src}.json')
            check(Path(__file__).with_name('p4578_bridge.py'),q['code'])
            t=q['results'][str(f)]
            a=p['results'][f'{src}{f}']['total']
            yy=center11(v[568:,:,[1,2,4,7]])-center11(v[568:,:,:1])
            pred=np.load(OUT78/'pred.npz')['src'+str(src)][f]
            for j,key in enumerate(p['model']):
                if key=='query20':continue
                err=yy-pred[:,j]
                g=1-(err**2).sum((0,3))/(yy**2).sum((0,3))
                need(np.allclose(g.ravel(),np.array(a[key]['gain'])[:,0],atol=1.e-6),'forecast')
                need(np.allclose(g[:2,3],np.array(t[key])[8:,0,0],atol=2.e-5),'bridge')
            loss=np.load(OUT78/f'loss{src}.npy')[f,:7].sum((0,2))
            need(np.allclose(1-loss[:-1]/loss[-1],[np.array(t[k])[0,:,0]for k in q['keys']]),'loss7')
    print('Verified 270 effects, 4640 rows, B13 local, hs20, causal order, P4577, blocked replay, signed predictions, bridge')
def finish():
    fs=[p for p in ROOT78.rglob('*') if p.is_file() and p!=ROOT78/'final.json']+list(Path(__file__).parent.glob('p4578*.*'))
    manifest=dict(phase=4578,prior=PR77,scope='Offline local, exposed panel, no client changes.',
       files={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(fs)})
    dst=ROOT78/'final.json'
    if dst.exists():need(jsonread(dst)==manifest,'manifest')
    else:save(dst,manifest)
    print(len(fs),sum(f.stat().st_size for f in fs),sha(dst))
if __name__=='__main__':
    verify()
    if sys.argv[-1]=='finish':finish()

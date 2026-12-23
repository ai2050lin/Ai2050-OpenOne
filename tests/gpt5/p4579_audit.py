"""Arithmetic and causal-order rechecks on the same workstation."""
from p4579_predict import *
def replay(f):
    raw=scores79(f)
    calc=jsonread(O/f'results{f}.json')
    check(Z/f'score_{f}.npy',calc['raw'])
    check(Path(__file__).with_name('p4579_stats.py'),calc['code'])
    with (O/f'items{f}.csv').open(encoding='utf-8-sig')as o:
        rows=list(csv.reader(o))[1:]
    need(len(rows)==2320 and np.array_equal(np.array([a[5:]for a in rows],int),raw.argmax(-1).reshape(2320,-1)),'csv')
    h=np.load(Z/f'hs26_{f}.npy',mmap_mode='r')
    tr=np.load(D/f'trace_{f}_25.npy')
    old=np.load(D/f'score_{f}.npy')
    for j in range(4):
        k=j//2*2
        def load_h(v):return (h[:,v].astype('u4')<<16).view('f4')
        diff=load_h(j)-load_h(2-k)
        need(np.allclose((diff*diff).mean(-1),tr[:,k,j%2,:,1],rtol=2e-6),'hs26 target')
        del diff
        for b0 in (0,1):
            need(np.array_equal(raw[:,j,6*b0],old[:,k,j%2+2*b0]),'P4578 endpoint')
    for layer in range(26,32):
        v=np.load(Z/f'dynamics_{f}_{layer}.npy').astype('f8')
        need((v[...,16:18]>=0).all()and(v[...,16:18]<=1.00001).all(),'mass')
        need(np.allclose(v[...,18]+2*v[...,20]+v[...,19],v[...,21],rtol=1.e-5,atol=1.e-16),'GU')
        need(np.allclose(np.sqrt(v[...,3].sum((0,2))/v[...,2].sum((0,2))),
              np.array(calc['trajectory']['all']['layers'])[:,layer-26,1,0]),'attention')
    for g,ids in splits.items():
        m=calc['scores'][g]['m']
        sub=raw.reshape(N,4,6,9,11)[ids].reshape(-1,6,9,11)
        dist=lambda z: z.var(-1).sum(0)
        scale=dist(sub[:,0,0]-sub[:,2,0])
        for j,key in enumerate(groups):
            def stored(keys):return np.array([m[key+'.'+a][0]for a in keys])
            goal=sub[:,2-j//2*2,:1]
            v=sub[:,j]
            need(np.allclose(1-dist(v-goal)/scale,stored(arms),atol=1.e-10),'gain')
            need(np.allclose(stored([a+'.delta'for a in arms]),stored(arms)-stored(['base']),atol=1.e-10),'increment')
            start=4*(j%2)
            other=sub[:,j^1,0]
            v2=sub[:,4+j//2,start:start+4]
            need(np.allclose(1-dist(v2-other[:,None])/dist(v[:,0]-other),stored(branches),atol=1.e-10),'clamp')
            tri=v[:,7]-v[:,0]
            simple=v[:,1]+v[:,2]+v[:,4]-3*v[:,0]
            pair=v[:,3]+v[:,5]+v[:,6]-3*v[:,0]-simple
            need(np.allclose([1-dist(t-tri)/dist(tri)for t in [simple,pair]],stored(['pred.sum','pred.second'])),'formula')
    print('frame',f,'108+48 G, 2320 rows, B25 histories, 8 P4578 endpoints and formulas OK')
def audit():
    prior=HOME79/'split1'
    chk=jsonread(O/'retry.json')
    check(Z.parent/'offline_plan.json',chk['plan'])
    check(prior/'local/index.json',chk['source'])
    check(prior/'offline_plan.json',jsonread(O/'analysis_plan.json')['plan'])
    oldplan=jsonread(prior/'offline_plan.json')
    check(prior/'runner.py.txt',oldplan['code']['p4579_gpu.py'])
    need(oldplan['design']==config['design'],'protocol')
    for fname,h in jsonread(prior/'local/index.json')['files'].items():
        if fname.endswith('.npy'):check(Z/fname,h)
    index=jsonread(Z/'index.json')
    need(index['state']=='completed'and config['offline']and not config['receipt'],'completion')
    for name,h in index['files'].items():check(Z/name,h)
    for name,h in config['code'].items():check(Path(__file__).with_name(name),h)
    for f in (0,1):replay(f)
    pr=jsonread(O/'prediction.json')
    check(Path(__file__).with_name('p4579_predict.py'),pr['code'])
    old=jsonread(OUT78/'ahead.json')
    for src in (0,1):
        pred=np.load(O/'pred.npz')['train'+str(src)]
        for dst in (0,1):
            k=f'{src}{dst}'
            y=response(dst)[L:]
            err=pred[dst]-y[:,None]
            sim=1-(err*err).sum((0,3))/(y*y).sum((0,2))
            tab=pr['results'][k]['total']
            for j,name in enumerate(pr['models']):
                need(np.allclose(sim[j],np.array(tab[name])[:,0],atol=1.e-7),'pred')
                if name in old['model']:
                    need(abs(sim[j,3]-old['results'][k]['total'][name]['gain'][1][0])<1.e-5,'P4578 prediction')
    if sys.argv[-1]=='finish':
        mix=jsonread(O/'mix.json')
        check(Path(__file__).with_name('p4579_mix.py'),mix['code'])
        for f in (0,1):
            ctr=jsonread(O/f'contrast{f}.json')
            check(Path(__file__).with_name('p4579_contrast.py'),ctr['code'])
            x=center11(scores79(f))
            for j in [0,2]:
                z=ctr['data']['all'][groups[j]]
                d=x[:,j,7]-x[:,j,6];e=x[:,j+1,7]-x[:,j+1,6]
                need(np.isclose(np.linalg.norm(e)/np.linalg.norm(d),z['ratio'][0]),'q effect ratio')
            for src in (0,1):
                z=mix['estimated'][str(src)]
                expected=np.array(z['tests'][str(f)]['residual']['conditional'])[:,0]
                x0=x[568:,:4]
                q=x0[:,:,1::2]-x0[:,:,:8:2]
                err=q[:,:,3]-np.einsum('jk,njkd->njd',np.array(z['conditional']),q[:,:,:3])
                need(np.allclose(expected,1-(err**2).sum((0,2))/(q[:,:,3]**2).sum((0,2))),'Q conditional')
        for src in (0,1):
            data=jsonread(O/f'transition{src}.json')
            check(Path(__file__).with_name('p4579_transition.py'),data['code'])
            need(not np.triu(np.array(data['coeff']),1).any(),'triangular')
            for dst in (0,1):
                e=np.load(O/f'transition{src}{dst}.npy').sum((0,3))
                need(np.allclose(1-e[:-1]/e[-1],np.array(data['results'][str(dst)]['g'])[:,:,0]),'transition')
        need(np.allclose(np.load(O/'preview.npy'),np.load(O/'transition00.npy')[:,[0,1,2,3,4,6]]),'first five')
    print('forecast and earlier B transfer checked')
def finish():
    files=[p for p in HOME79.rglob('*')if p.is_file()and p!=HOME79/'final.json']+list(Path(__file__).parent.glob('p4579*.*'))
    m=dict(phase=4579,parent=PRE78,scope='Local offline only. No client changes. Prior panel.',files={f.relative_to(ROOT).as_posix():sha(f)for f in sorted(files)})
    dst=HOME79/'final.json'
    if dst.exists():need(jsonread(dst)==m,'final')
    else:save(dst,m)
    print(len(files),sum(f.stat().st_size for f in files),sha(dst))
if __name__=='__main__':
    if sys.argv[-1]in ('0','1'):replay(int(sys.argv[-1]))
    else:
        audit()
        if sys.argv[-1]=='finish':finish()

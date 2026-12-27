"""Independent replay and count audit, read-only unless --seal is explicit."""
from p4691_panel import *
from PIL import Image
def verify():
    for name in ['seal','predict_lock','analysis_lock','supplement_lock','retry_lock']:old.verify(B/(name+'.json'))
    resources={}
    last=''
    for stage in ['qt','q','gt','g','qm','gm']:
        d=B/stage
        plan=read(d/'plan.json')
        assert plan['offline']and plan['start']>=last and plan['seal']==sha(B/'seal.json')
        log=(d/'progress.log').read_text()
        last=log.splitlines()[-1][:19]
        assert 'complete 100/100'in log
        for fn,h in read(d/'done.json').items():assert sha(d/fn)==h
        a=read(d/'audit.json')
        assert max(a['errors'].values(),default=0)<.005
        assert a['n']==(144 if stage.endswith('t')else 192)
        def peak(key):return max(float(v)for v in re.findall(key+'=([0-9.]+)',log))
        resources[stage]=dict(start=plan['start'],end=last,allocated=peak('peak'),shared=peak('shared'),**a)
        print(stage,resources[stage])
        if len(stage)>1:continue
        tag=plan['tag']
        assert log.index(' B13 ')<log.index(' forecast-locked ')<log.index(' B14 ')
        lock=read(d/'lock.json')
        assert lock['digest']==sha(d/'forecast.npz')and lock['train']==sha(B/(stage+'t')/'done.json')
        assert all(sha(d/f'f{k}.npy')==v for k,v in lock['features'].items())
        seen={}
        for split in ['dev','test']:
            rows=read(B/f'{tag}_{split}.json')
            for i,r in enumerate(rows):
                assert r['group']==list(vocabulary)[(i//6)%8]
                assert r['hi']-r['lo']==1+int((i//2)%3>0)
                for token in r['ids'][r['lo']:r['hi']]:assert seen.setdefault(token,r['word'])==r['word']
        assert len(set(seen.values()))==168
        z=np.load(d/'arms.npz')
        p=np.load(d/'forecast.npz')
        stats=read(B/f'{tag}_score.json')
        counts=dict(tp=0,fp=0,fn=0,tn=0,strict=0,third=0,thirdExact=0)
        errors=[];gaps=[];hits=0
        for i in range(96):
            pred=[sum(p[f'14_{j}_{f}_joint'][i]for j in range(3))/3 for f in [0,1]]
            x,y=z['base'][2*i:2*i+2].astype(float)
            start,end=x.argmax(),y.argmax()
            first,second=pred[0].argmax(),pred[1].argmax()
            shift=start!=end
            guess=first!=second
            counts[('t'if shift==guess else 'f')+('p'if guess else 'n')]+=1
            exact=shift and first==start and second==end
            third=end not in x.argsort()[-2:]
            counts['strict']+=int(exact)
            counts['third']+=int(third)
            counts['thirdExact']+=int(exact and third)
            hits+=int(first==start)
            runner=x.argsort()[-2]
            gaps.append(abs(x[start]-x[runner]-pred[0][start]+pred[0][runner]))
            errors.append(np.mean((x-x.mean()-pred[0])**2))
        table=stats['prediction']['joint']
        assert all(table['flips'][key]==v for key,v in counts.items())
        assert hits==table['flips']['initial']
        assert abs(np.mean(errors)-table['metrics']['mse'])<1e-8
        assert abs(np.mean(gaps)-table['metrics']['gap'])<1e-8
        for k in [8,14]:
            diff=[]
            for i in range(3):
                for label in ['wrongD','ownD']:
                    e=z[f'{k}_{i}_{label}'].astype(float)-z['base']
                    diff.append(np.var(e,axis=1).mean()*(1 if label=='wrongD'else -1))
            assert abs(sum(diff)/3-stats[str(k)]['gain']['DvsWrong']['value'][0])<1e-8
        from p4691_geometry import compare
        a,b=[np.load(root/'last.npy',mmap_mode='r') for root in (B/(stage+'t'),d)]
        geom=read(B/f'{tag}_geometry.json')
        for depth,summary in enumerate(geom['curve']):
            metrics,_=compare(a[depth].reshape(3,24,2,-1),b[depth].reshape(96,2,-1))
            assert np.allclose(summary['probe']['vote'],metrics['probe']['vote'],atol=1e-8)
        assert len(geom['curve'])==41
        cross=read(B/f'{tag}_cross.json')
        v=np.load(B/(stage+'m')/'cross.npz')
        for mode in ['open','off']:
            for name in ['intact','neither','angleD','ownD']:
                arms=[v[mode]] if name=='intact' else [(z if mode=='open' and name=='neither' else v)[('' if mode=='open' and name=='neither' else mode)+f'14_{j}_{name}']for j in range(3)]
                result=np.mean([np.mean(u.argmax(-1)==z['base'].argmax(-1))for u in arms])
                assert abs(result-cross[mode][name]['matches']['value'][0])<1e-8
    for key in ['route','rescue','case','prediction','reread','map']:
        Image.open(B/f'{key}.png').verify()
    path=B/'final.json'
    if '--seal'in sys.argv:
        assert not path.exists() and (B/'README.md').exists()
        write(B/'resources.json',resources)
    files=sorted([f for f in B.rglob('*')if f.is_file()and f!=path]+list((ROOT/'tests/gpt5').glob('p4691_*.py')))
    if '--seal'in sys.argv:
        write(path,dict(phase=4691,time=time.strftime('%F %T'),offline=True,n=len(files),
            size=sum(f.stat().st_size for f in files),files={f.relative_to(ROOT).as_posix():sha(f)for f in files}))
    if path.exists():
        doc=read(path)
        assert set(doc['files'])=={f.relative_to(ROOT).as_posix()for f in files}
        for fn,h in doc['files'].items():assert sha(ROOT/fn)==h
        print(doc['n'],doc['size'],sha(path))
if __name__=='__main__':verify()

"""Read-only integrity check by default. Independently recompute forecasts' outcome counts."""
from p4690_panel import *
from PIL import Image
def verify():
    old.verify(B/'seal.json')
    old.verify(B/'predict_lock.json')
    old.verify(B/'analysis_lock.json')
    assert sha(B/'interrupt/initial_predict.txt')==read(B/'interrupted_lock.json')[str(Path('tests/gpt5/p4690_predict.py'))]
    last=''
    resources={}
    for key in ['qt','interrupt','q','gt','g']:
        d=B/key
        plan=read(d/'plan.json')
        assert plan['offline']and plan['start']>=last and plan['seal']==sha(B/'seal.json')
        log=(d/'progress.log').read_text()
        last=log.splitlines()[-1][:19]
        if key=='interrupt':
            assert 'f4.npy'in (d/'error.log').read_text() and not (d/'arms.npz').exists()
            continue
        for fn,h in read(d/'done.json').items():assert sha(d/fn)==h,fn
        assert 'complete 100/100'in log
        audit=read(d/'audit.json')
        assert max(audit['errors'].values(),default=0)<.005
        assert audit['n']==(604 if key.endswith('t')else 1316)
        def peak(k):return max(float(v)for v in re.findall(k+'=([0-9.]+)',log))
        resources[key]=dict(start=plan['start'],end=last,allocated=peak('peak'),shared=peak('shared'),**audit)
        print(key,resources[key])
        if key.endswith('t'):continue
        assert log.index(' B13 ')<log.index(' forecast-locked ')<log.index(' B14 ')
        tag=plan['tag']
        lock=read(d/'lock.json')
        assert lock['digest']==sha(d/'forecast.npz') and lock['train']==sha(B/(key+'t')/'done.json')
        assert all(sha(d/f'f{k}.npy')==h for k,h in lock['features'].items())
        a=np.load(d/'forecast.npz')
        z=np.load(d/'arms.npz')
        report=read(B/f'{tag}_objects.json')
        data=read(B/f'{tag}_test.json')
        dev=read(B/f'{tag}_dev.json')
        assert not set(r['obj']for r in data)&set(r['obj']for r in dev)
        assert all(r['family']==list(groups)[i//72]for i,r in enumerate(data[:576]))
        assert all(r['family']==list(groups)[i//24]for i,r in enumerate(dev[:192]))
        for f in [1,2]:
            count=dict(tp=0,fp=0,fn=0,tn=0,third=0,strict=0,thirdExact=0,hit=0)
            errors=[]
            for i in range(96):
                for j in range(2):
                    x=z['base'][i*6+j].astype(float)
                    y=z['base'][i*6+2*f+j].astype(float)
                    p=a[f'14_0_{j}_joint'][i]
                    v=a[f'14_{f}_{j}_joint'][i]
                    est=(p+v).argmax()
                    actual=x.argmax()!=y.argmax()
                    switch=p.argmax()!=est
                    exact=actual and p.argmax()==x.argmax() and est==y.argmax()
                    third=y.argmax()not in x.argsort()[-2:]
                    count['third']+=int(third)
                    count['strict']+=int(exact)
                    count['thirdExact']+=int(third and exact)
                    count['hit']+=int(est==y.argmax())
                    count[('t'if actual==switch else 'f')+('p'if switch else 'n')]+=1
                    errors.append(np.mean(((y-y.mean())-(x-x.mean())-v)**2))
            assert abs(np.mean(errors)-report['metrics'][str(f)]['joint']['mse'][0])<1e-8
            assert all(report['flip'][str(f)]['joint'][k]==c for k,c in count.items())
        pairs=read(B/'pairs.json')
        assert len(set(i for pair in pairs for i in (pair['a'],pair['b'])))==len(pairs)*2
        for pair in pairs:
            for j in [pair['a'],pair['b']]:
                r=data[576+j*4]
                assert r['names'][0].split()[0]==pair['genus'] and r['gold']==pair['gold']
    for name in ['route','causal','prediction','case']:
        Image.open(B/(name+'.png')).verify()
    path=B/'final.json'
    if '--seal'in sys.argv:
        assert not path.exists() and (B/'README.md').exists()
        write(B/'resources.json',resources)
    files=sorted([f for f in B.rglob('*')if f.is_file()and f!=path]+list((ROOT/'tests/gpt5').glob('p4690_*.py')))
    if '--seal'in sys.argv:
        write(path,dict(phase=4690,time=time.strftime('%F %T'),offline=True,n=len(files),
            size=sum(f.stat().st_size for f in files),files={f.relative_to(ROOT).as_posix():sha(f)for f in files}))
    if path.exists():
        doc=read(path)
        assert set(doc['files'])=={f.relative_to(ROOT).as_posix()for f in files}
        for fn,h in doc['files'].items():assert sha(ROOT/fn)==h
        print(doc['n'],doc['size'],sha(path))
if __name__=='__main__':verify()

from p4725_score import *
check_write(R,1<<28)
for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
for t in MODELS:
    d=R/t
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    a=read(d/'results.json')['main']
    v=np.array(a['R'])
    for q,j in enumerate(read(d/'metric_fresh_n.json')):
        l=read(d/'ledger.json')[q]
        assert abs(j['actual']-l['nativeCancel'])<1e-7
        assert abs(v[4,q]-v[2,q]-l['sum'])<1e-7
    assert max(read(d/'audit.json').values())<.005
    assert max(read(d/'readback.json').values())<.005
    print(t,read(d/'plan.json')['start'],read(d/'forecast.json')['time'])
files=[f for f in R.rglob('*')if f.is_file()and f.name!='final.json']+list(R.parent.parent.glob('p4725*.py'))
v={str(f.relative_to(ROOT)):sha(f)for f in files}
if (R/'final.json').exists():assert read(R/'final.json')==v
else:write(R/'final.json',v)
print('verified',len(v),'bytes',sum(f.stat().st_size for f in files))

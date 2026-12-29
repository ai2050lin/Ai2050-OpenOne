from p4726_score import *
check_write(R,1<<29)
for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h,k
rerun=read(R/'retry.json')
assert rerun['script']==sha(ROOT/'tests/gpt5/p4726_retry.py')
for k,h in rerun['before'].items():
    if k.endswith(('npz','npy')):
        assert sha(R/'qwen'/k)==h,k
    else:assert sha(R/'attempt1'/k)==h
for t in MODELS:
    d=R/t
    assert read(d/'plan.json')['retry']==sha(R/'retry.json')
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    assert max(read(d/'audit.json').values())<.005
    a=read(d/'readback.json');assert a['contrast']<1e-7
    m=read(d/'effects.json')
    for k in groups:
        for f in ['latin','alias']:
            x=read(d/'axes.json')['L3'][k+'_'+f+'_season']
            assert abs(sum(x['credit'])-m[k][f]['modes']['L3']['contrast'][0])<1e-6
    print(t,read(d/'plan.json')['start'],read(d/'forecast.json')['time'])
files=[f for f in R.rglob('*')if f.is_file()and f.name!='final.json']+list(R.parent.parent.glob('p4726*.py'))
v={str(f.relative_to(ROOT)):sha(f)for f in files}
if (R/'final.json').exists():assert read(R/'final.json')==v
else:write(R/'final.json',v)
print('verified',len(v),'bytes',sum(f.stat().st_size for f in files))

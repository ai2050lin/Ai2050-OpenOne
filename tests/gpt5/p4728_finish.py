from p4728_score import *
check_write(R,1<<28)
for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
assert sha(R/'secondary.md')=='35dcddff38fcecc2837bd0c02242e91a308852ee1b77d95199d389e7d5f5a9a6'
for t in MODELS:
    d=R/t
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    assert max(read(d/'audit.json').values())<.005
    for k in ['reported','typical']:
        assert read(d/'readback.json')[k]['error']<1e-7
    print(t,read(d/'prediction.json')['time'],read(d/'alias.json')['four'])
files=[f for f in R.rglob('*')if f.is_file()and f.name!='final.json']+list(R.parent.parent.glob('p4728*.py'))
values={str(f.relative_to(ROOT)):sha(f)for f in files}
if (R/'final.json').exists():assert read(R/'final.json')==values
else:write(R/'final.json',values)
print('verified',len(values),'bytes',sum(f.stat().st_size for f in files))

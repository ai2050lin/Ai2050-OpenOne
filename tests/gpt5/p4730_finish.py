from p4730_panel import *
check_write(R,1<<28)
for root in [R,R/'recheck']:
    for f,h in read(root/'seal.json').items():assert sha(ROOT/f)==h,f
    for tag in MODELS:
        d=root/tag
        for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
        assert read(d/'plan.json')['seal']==sha(root/'seal.json')
        assert 'complete' in (d/'progress.log').read_text('utf8').splitlines()[-1]
        if root==R:
            assert read(d/'check.json')['maxerr']<1e-8
            assert max(read(d/'audit.json').values())<.005
            st=read(d/'stats.json')
            for name in 'XER':
                b=st['factorial'][name]
                assert abs(sum(b[k][0]for k in ['S','N','T','SNT'])-1)<1e-8
            print(tag,read(d/'audit.json'),st['forecast']['main']['cross14'])
        else:print('recheck',tag,read(d/'result.json')['error'])
assert (R/'README.md').exists()
files=[f for f in R.rglob('*')if f.is_file()and f.name!='final.json']+list(R.parent.parent.glob('p4730*.py'))
values={str(f.relative_to(ROOT)):sha(f)for f in files}
if (R/'final.json').exists():assert read(R/'final.json')==values
else:write(R/'final.json',values)
print('verified',len(values),'bytes',sum(f.stat().st_size for f in files))

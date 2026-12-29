from p4727_score import *
check_write(R,1<<28)
for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
for t in MODELS:
    d=R/t
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    assert read(d/'readback.json')['error']<3e-15
    assert np.load(d/'stages.npy').shape==(4,43,2000,17)
    assert np.load(d/'joint.npy').shape==(8,9,2000,17)
    assert np.load(d/'ablation.npy').shape==(8,2000,17)
    a=read(d/'score.json')
    diag=read(d/'diagnostic.json')
    for r in diag['rotation']['other'].values():assert abs(r['error'])<.004
    base=np.load(d/'base.npy')
    for r in read(d/'case71.json')['cases']:
        assert vocab[base[r['row'],:11].argmax()]==r['win']
    print(t,read(d/'plan.json')['start'],read(d/'case71.json')['correct'])
files=[f for f in R.rglob('*')if f.is_file()and f.name!='final.json']+list(R.parent.parent.glob('p4727*.py'))
values={str(f.relative_to(ROOT)):sha(f)for f in files}
if (R/'final.json').exists():assert read(R/'final.json')==values
else:write(R/'final.json',values)
print('verified',len(values),'bytes',sum(f.stat().st_size for f in files))

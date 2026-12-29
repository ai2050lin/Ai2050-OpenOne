from p4729_score import *
check_write(R,1<<28)
for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
ok=[];nooverlap=[]
for tag in MODELS:
    d=R/tag
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    assert max(read(d/'audit.json').values())<.005
    assert read(d/'check.json')['error']<1e-8
    assert sha(d/'forecast.npy')==read(d/'forecast_hash.json')['sha']
    assert sha(R/'seal.json')==read(d/'plan.json')['seal']
    lines=(d/'progress.log').read_text('utf8').splitlines()
    assert next(i for i,l in enumerate(lines)if 'sealed forecasts' in l)<next(i for i,l in enumerate(lines)if f" B{read(d/'forecast_hash.json')['before']} "in l)
    rows=read(R/f'{tag}.json')['rows']
    toks=[set(r['ids'][r['lo']:r['end']])for r in rows[::2]]
    nooverlap.append(np.array([u.isdisjoint(v) for u,v in zip(toks[::2],toks[1::2])]).reshape(N,4))
    ok.append(np.load(d/'correct.npy').all(-1))
    print(tag,lines[-1])
overlap=np.array(nooverlap).all(0)
both=np.array(ok).all(0)
def count(a):return [int(a.sum()),int(a.reshape(-1,2).all(1).sum())]
out=dict(dual=count(both),no_overlap=count(overlap),strict=count(overlap&both),new_strict=count((overlap&both)[fresh]))
write(R/'joint.json',out)
print(out)
if 'audit' not in sys.argv:
    assert (R/'README.md').is_file()
    files=[f for f in R.rglob('*')if f.is_file()and f.name!='final.json']+list(R.parent.parent.glob('p4729*.py'))
    values={str(f.relative_to(ROOT)):sha(f)for f in files}
    if (R/'final.json').exists():assert read(R/'final.json')==values
    else:write(R/'final.json',values)
    print('verified',len(values),'bytes',sum(f.stat().st_size for f in files))

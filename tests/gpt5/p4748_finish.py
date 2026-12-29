"""Local audit packet and retained evidence. Does not contact a registry."""
from p4748_cases import cases
from p4748_tables import tables
from p4748_plot import plot
from p4748_sources import *
def check():
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    for k in MODELS:
        d=R/k
        assert read(d/'plan.json')['seal']==sha(R/'seal.json')
        for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
        assert max(read(R/f'{k}_verify.json').values())<.01
        assert len(read(R/f'{k}_chain.json')['passed'])==4
        assert len(read(R/f'{k}_identity.json'))==2
    final=read(R/'final.json')
    for f,h in final['sha256'].items():assert sha(ROOT/f)==h,f
    assert final['run']==read(R/'conclusion.json')['run']
    print('verified',final['run'],len(final['sha256']),final['bytes'])
def finish():
    audit=read(R/'verified.json');assert len(audit)==319
    stats={}
    for k in MODELS:
        stats[k]={q:read(R/f'{k}_{q}.json') for q in ('chain','pairs','identity','behavior','reference','verify')}
    run='p4748-'+sha(R/'seal.json')[:16]
    write(R/'conclusion.json',dict(run=run,created=time.strftime('%F %T'),status='offline_only',git='4cf790797bfc30ef4e8554fbc570b4892d730df6 plus local files',numpy=np.__version__,
          results=stats,common=read(R/'joint.json'),rows=16848,protocol='protocol.md',summary=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]))
    files=[f for f in R.rglob('*') if f.is_file()and f.name!='final.json']+list(src.glob('p4748*.py'))
    write(R/'final.json',dict(run=run,sha256={str(f.relative_to(ROOT)):sha(f)for f in files},bytes=sum(f.stat().st_size for f in files),
        retain='Local evidence. Inputs, weights and older raw source references verified.json, protocol and code seal.json, single-object predictions and calibration matches, original intervention scores, paired tests, per-row ledger and final report. All retained for offline reproduction.'))
if __name__=='__main__':
    if 'tables'in sys.argv:tables();plot();cases()
    else:
        if 'check'not in sys.argv:finish()
        check()

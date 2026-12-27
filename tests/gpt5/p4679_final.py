"""Seal the offline inventory after checks, independently re-read on invocation."""
from p4679_panel import *
check_write(B,1<<20)
old.verify(B/'seal.json')
for stage in ['qt','gt','q','g']:
    d=B/stage
    assert read(d/'plan.json')['seal']==sha(B/'seal.json')
    assert max(read(d/'audit.json')['err'].values())<.005
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
target=B/'final.json'
if not target.exists():
    fs=[f for f in B.rglob('*') if f.is_file()]+list(code.glob('p4679_*.py'))
    for tag in models:
        assert read(B/f'{tag}_check.json')['curves']==12
    write(target,dict(phase=4679,local=time.strftime('%F %T'),offline=True,weights_changed=False,
         n=len(fs),size=sum(f.stat().st_size for f in fs),files={f.relative_to(ROOT).as_posix():sha(f) for f in fs}))
doc=read(target)
for f,h in doc['files'].items():assert sha(ROOT/f)==h,f
print('checked',doc['n'],doc['size'],sha(target))

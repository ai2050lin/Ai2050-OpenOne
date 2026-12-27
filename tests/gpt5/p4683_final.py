"""Seal local artifacts, or verify them without changing any record."""
from p4683_panel import *
check_write(B,1<<20)
old.verify(B/'seal.json')
old.verify(B/'verified.json')
for tag in models:
    path=B/tag[0]
    plan=read(path/'plan.json')
    assert plan['offline'] and plan['seal']==sha(B/'seal.json')
    assert max(read(path/'audit.json')['errors'].values())<.005
    for key,h in read(path/'done.json').items():assert sha(path/key)==h,key
    aud=read(B/f'{tag}_audit.json')
    assert max(aud['mean']+aud['role'])<.005 and aud['rows']==1728
    assert read(B/f'{tag}_summary.json')['changed']==1152
    for k in [0,8,20]:
        seal=read(path/f'forecast{k}.json')
        assert seal['digest']==sha(path/f'forecast{k}.npz')
        assert seal['time']<next(v[:19] for v in (path/'progress.log').read_text().splitlines() if ' B28 ' in v)
assert not read(B/'view_check.json')['errors']
target=B/'final.json'
files=sorted([p for p in B.rglob('*') if p.is_file() and p!=target]+list(code.glob('p4683_*.py'))+[code/'p4683_check.cjs'])
if not target.exists() and '--seal' in sys.argv:
    assert (B/'README.md').exists()
    write(target,dict(phase=4683,created=time.strftime('%F %T'),offline=True,weights_changed=False,n=len(files),
        size=sum(p.stat().st_size for p in files),files={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
if target.exists():
    doc=read(target)
    assert len(files)==doc['n']
    for p,h in doc['files'].items():assert sha(ROOT/p)==h,p
    print(doc['n'],doc['size'],sha(target))

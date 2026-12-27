"""Recheck immutable stage locks, GPU runs, FP64 audit and corrected export."""
from p4680_panel import *
import csv
check_write(B,1<<20)
for f in ['seal','extra_lock','repair_lock']:
    old.verify(B/f'{f}.json')
for stage in ['qt','gt','q','g','qr','gr']:
    d=B/stage
    assert read(d/'plan.json')['seal']==sha(B/'seal.json')
    assert max(read(d/'audit.json')['errors'].values())<.005
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
for tag in models:
    a=read(B/f'{tag}_audit.json')
    assert (a['main'],a['extra'])==(1152,624)
    assert max(max(x) for x in a['cpu'].values())<.005
    with open(B/f'{tag}_cases.csv',encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    valid=[x for x in records if x['equal1']]
    assert len(records)==1760 and len(valid)==624
    diff=np.mean([sum(float(r['equal'+k])-float(r['other'+k]) for k in '12')/2 for r in valid])
    assert abs(diff-read(B/f'{tag}_mechanism.json')['transfer']['different'][0])<.00001
    print(tag,len(records),len(valid),diff)
target=B/'final.json'
fs=sorted([f for f in B.rglob('*') if f.is_file() and f!=target]+list(code.glob('p4680_*.py')))
if not target.exists() and '--seal' in sys.argv:
    assert (B/'README.md').is_file()
    write(target,dict(phase=4680,local=time.strftime('%F %T'),offline=True,weights_changed=False,
         n=len(fs),size=sum(f.stat().st_size for f in fs),files={f.relative_to(ROOT).as_posix():sha(f) for f in fs}))
if target.exists():
    doc=read(target)
    assert set(doc['files'])=={f.relative_to(ROOT).as_posix() for f in fs}
    for f,h in doc['files'].items():assert sha(ROOT/f)==h,f
    print('checked',doc['n'],doc['size'],sha(target))

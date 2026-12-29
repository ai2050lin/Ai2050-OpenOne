"""Offline integrity record. Run after reporting, no weight changes."""
from p4732_panel import *
bundles=[*[(R/tag,'done.json')for tag in MODELS],(R/'follow','done.json'),*[(R/'amp'/tag,'done.json')for tag in MODELS]]
for d,fn in bundles:
    for f,h in read(d/fn).items():assert sha(d/f)==h
    assert max(read(d/'audit.json').values())<.01
for d in (R,R/'amp',R/'follow'):
    for f,h in read(d/'seal.json').items():assert sha(ROOT/f)==h
assert sha(src/'p4732_glm.py')==read(R/'retry.json')['sha']
for tag in MODELS:
    assert max(read(R/(tag+'_audit.json')).values())<.01
    for name in ['report','detail','ledger','units']:
        assert (R/(tag+'_'+name+('.json'if name in ['report','detail']else '.csv'))).is_file()
    assert (R/'amp'/tag/'report.json').is_file()
    assert len(list(csv.DictReader((R/(tag+'_units.csv')).open(encoding='utf8'))))==128
files=[f for f in R.rglob('*') if f.is_file()and f!=R/'final.json']+list(src.glob('p4732*.py'))
rec=dict(offline=True,checked=time.strftime('%F %T'),workers=len(bundles),artifacts=len(files),bytes=sum(f.stat().st_size for f in files),sha256={str(f.relative_to(ROOT)):sha(f)for f in files})
write(R/'final.json',rec)
print(rec['checked'],len(files),rec['bytes'])

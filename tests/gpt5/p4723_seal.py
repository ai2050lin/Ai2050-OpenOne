from p4723_panel import *
check_write(R,10<<30)
assert not (R/'seal.json').exists()
a=read(R/'verified.json')
assert a=={**read(P/'p4697/snapshots.json'),**read(prev/'final.json')}
files=[case,US,AU,*orders,R/'protocol.md',*R.glob('*.json'),*R.parent.parent.glob('p4723*.py')]
files.extend(R.parent.parent/f for f in ['p4722_panel.py','p4722_run.py','p4609_stream.py','p4667_run.py','p4668_run.py','p4612_base.py','research_models.py'])
for tag in MODELS:
    f=prev/tag
    files.extend([f/'test.npz',f/f"groups{round(describe(tag)['blocks']*.85)}.npz",*[f/f'h{i}.npz'for i in (0,8,14)]])
    assert read(R/(tag+'.json'))==material(tag,read(R/'pairs.json'))
write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
print('sealed',time.strftime('%F %T'))

from p4722_panel import *
check_write(R,16<<30)
assert not (R/'seal.json').exists()
assert read(R/'verified.json')==read(P/'p4697/snapshots.json')
assert sha(extra)==read(extra.parent/'final.json')[str(extra.relative_to(ROOT))]
files=[US,AU,extra,*orders,US.with_name('README.md'),P/'p4697/snapshots.json',R/'protocol.md',*R.glob('*.json')]
files+=[ROOT/'tests/gpt5'/f for f in ['p4722_panel.py','p4722_run.py','p4722_seal.py','p4667_run.py','p4668_run.py','p4612_base.py','p4609_stream.py','p4609_panel.py','research_models.py']]
write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in files})
print('sealed',time.strftime('%F %T'))

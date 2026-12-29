from p4724_panel import *
check_write(R,10<<30)
assert not (R/'seal.json').exists()
assert read(R/'verified.json')=={**read(P/'p4697/snapshots.json'),**read(P/'p4723/final.json')}
pairs=make()
assert pairs==read(R/'pairs.json')
assert len({v['n'].split()[0]for p in pairs if p['split']=='test' for v in p['pair']})==168
for t in MODELS:
    d=read(R/f'{t}.json')
    assert d==doc24(t,pairs)
    tok=Tokenizer.from_file(str(MODELS[t]/'tokenizer.json'))
    assert all(tok.encode(' '+w,add_special_tokens=False).ids==c for w,c in zip(vocab,d['cols']))
    assert len(d['rows'])==6064
src=R.parent.parent
files=[US,AU,*orders,extra,R/'protocol.md',*R.glob('*.json'),*src.glob('p4724*.py')]
files.extend(src/(n+'.py')for n in ['p4723_run','p4722_run','p4722_panel','p4667_run','p4668_run','p4609_stream','p4612_base','research_models'])
write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
print(time.strftime('%F %T'),len(files))

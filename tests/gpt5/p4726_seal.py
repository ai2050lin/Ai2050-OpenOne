from p4726_panel import *
check_write(R,12<<30)
assert not (R/'seal.json').exists()
assert read(R/'verified.json')=={**read(P/'p4697/snapshots.json'),**read(prev/'final.json')}
pairs=make26()
assert pairs==read(R/'pairs.json')
assert len({p['pair'][0]['n'].split()[0]for p in pairs if p['group']=='within'})==122
for t in MODELS:
    d=read(R/f'{t}.json')
    assert d==panel(t,pairs)
    tok=Tokenizer.from_file(str(MODELS[t]/'tokenizer.json'))
    assert all(tok.encode(' '+w,add_special_tokens=False).ids==c for w,c in zip(vocab,d['cols']))
    assert len(d['rows'])==4608
src=R.parent.parent
files=[case,R/'protocol.md',*R.glob('*.json'),*src.glob('p4726*.py')]
files.extend(src/(n+'.py')for n in ['p4725_panel','p4725_predict','p4725_run','p4724_panel','p4724_predict','p4724_run','p4723_run','p4722_run','p4722_panel','p4667_run','p4668_run','p4609_stream','p4612_base','research_models'])
write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
print(time.strftime('%F %T'),len(files))

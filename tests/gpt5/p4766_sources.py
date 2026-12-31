from p4765_panel import *
prior64=previous
previous=R
R=P/'p4766';release=base/'p4766'
if __name__=='__main__':
    check_write(R,10<<30);R.mkdir(exist_ok=True)
    fs={f:h for f,h in read(previous/'verified.json').items()if f.startswith('models')or f.endswith('mmlu_test.parquet')}
    fs.update(read(previous/'final.json')['sha256'])
    for f in (old,lastR,prior64):fs[str((f/'rows.json').relative_to(ROOT))]=(read(lastR/'verified.json')|read(prior64/'verified.json')|read(previous/'verified.json'))[str((f/'rows.json').relative_to(ROOT))]
    for k,m in MODELS.items():
        assert describe(k)==read(previous/f'{k}.json')['model']
        for f in [*m.glob('*.safetensors'),m/'config.json',m/'tokenizer.json']:assert str(f.relative_to(ROOT))in fs
    for i,(p,h)in enumerate(fs.items()):
        if i%10==0:print(time.strftime('%T'),i,len(fs),flush=True)
        assert sha(ROOT/p)==h,p
    write(R/'verified.json',fs)

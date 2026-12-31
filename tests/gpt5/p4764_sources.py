"""Local only. Validate roster, frozen memberships, tokenizer and upstream corpus files."""
from p4763_panel import *
lastR=R
R=P/'p4764'
release=base/'p4764'
if __name__=='__main__':
    check_write(R,12<<30);R.mkdir(exist_ok=True)
    files={p:h for p,h in read(lastR/'verified.json').items() if p.startswith('models')or p.endswith(('mmlu_test.parquet','p4752\\rows.json','p4762\\rows.json'))}
    files.update(read(lastR/'final.json')['sha256'])
    for f in [old/'rows.json',mmlu,P/'p4752'/'rows.json']:assert str(f.relative_to(ROOT)) in files
    for k,m in MODELS.items():
        assert describe(k)==read(lastR/f'{k}.json')['model']
        for f in [*m.glob('*.safetensors'),m/'config.json',m/'tokenizer.json']:assert str(f.relative_to(ROOT))in files
    for i,(p,h)in enumerate(files.items()):
        if i%6==0:print(time.strftime('%T'),i,len(files),p,flush=True)
        assert sha(ROOT/p)==h,p
    write(R/'verified.json',files)

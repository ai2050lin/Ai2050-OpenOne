from p4752_sources import *
R=P/'p4786'
if __name__=='__main__':
    check_write(R,12<<30);R.mkdir(exist_ok=True)
    files={k:v for k,v in read(P/'p4752/verified.json').items() if k.startswith('models')}
    for tag,folder in MODELS.items():
        for f in [*folder.glob('*.safetensors'),folder/'tokenizer.json',folder/'config.json']:
            assert str(f.relative_to(ROOT)) in files
        print(describe(tag),flush=True)
    for i,(k,h)in enumerate(files.items()):
        print(time.strftime('%T'),i+1,len(files),k,flush=True)
        assert sha(ROOT/k)==h
    for f in [P/'p4752/rows.json',P/'p4753/atlas.md',*[src/(n+'.py') for n in 'research_models p4609_stream p4726_run p4747_run p4732_run p4752_run p4752_words p4752_sources p4667_run'.split()]]:
        files[str(f.relative_to(ROOT))]=sha(f)
    write(R/'verified.json',files)

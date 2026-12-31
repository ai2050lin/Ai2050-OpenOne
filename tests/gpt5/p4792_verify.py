from p4752_sources import *
R=P/'p4792';old=P/'p4788';atlas=ROOT/'research/gpt5/native_atlas/p4792'
if __name__=='__main__':
    check_write(R,12<<30);R.mkdir(exist_ok=True);assert not (R/'verified.json').exists()
    files={k:v for k,v in read(old/'verified.json').items()if k.startswith('models')}
    h=read(old/'final.json')['sha256']
    for tag,folder in MODELS.items():
        print(describe(tag))
        for p in [*folder.glob('*.safetensors'),folder/'tokenizer.json',folder/'config.json']:assert str(p.relative_to(ROOT))in files
        for p in [old/tag/'lock.npz',old/tag/'outputs.json',old/(tag+'.json')]:
            k=str(p.relative_to(ROOT));files[k]=h[k]
    for p in [old/'panel.json',src/'p4788_run.py',src/'p4788_panel.py']:
        k=str(p.relative_to(ROOT));files[k]=h[k]
    for i,(k,v)in enumerate(files.items()):
        print(time.strftime('%T'),i+1,len(files),k,flush=True);assert sha(ROOT/k)==v
    for k in 'research_models p4609_stream p4612_base p4752_sources p4667_run p4787_retry p4787_judge p4787_panel p4788_judge'.split():
        p=src/(k+'.py');files[str(p.relative_to(ROOT))]=sha(p)
    for p in [ROOT/'tools/power_analysis.py',old/'final.json',P/'p4791/final.json']:files[str(p.relative_to(ROOT))]=sha(p)
    write(R/'verified.json',files)

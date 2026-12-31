from p4752_sources import *
import json
R=P/'p4788';old=P/'p4787'
if __name__=='__main__':
    check_write(R,8<<30);R.mkdir(exist_ok=True)
    files={k:v for k,v in read(old/'verified.json').items() if k.startswith('models')}
    for tag,folder in MODELS.items():
        for f in [*folder.glob('*.safetensors'),folder/'tokenizer.json',folder/'config.json']:
            assert str(f.relative_to(ROOT)) in files
        print(describe(tag),flush=True)
    for i,(k,h)in enumerate(files.items()):
        print(time.strftime('%T'),i+1,len(files),k,flush=True)
        assert sha(ROOT/k)==h
    keep=read(old/'final.json')['sha256']
    for f in [old/'panel.json',old/'conclusion.json',src/'p4787_panel.py',src/'p4787_verify.py',src/'p4787_retry.py',*[old/k/'lock.npz' for k in MODELS]]:
        k=str(f.relative_to(ROOT));assert sha(f)==keep[k];files[k]=keep[k]
    for f in [old/'final.json',ROOT/'tools/power_analysis.py',*[src/(n+'.py')for n in 'research_models p4609_stream p4612_base p4752_sources p4667_run p4786_tail'.split()]]:
        files[str(f.relative_to(ROOT))]=sha(f)
    write(R/'verified.json',files)

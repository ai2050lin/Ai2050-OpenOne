from p4722_panel import ROOT,P,check_write,sha,read,write,Tokenizer,MODELS,describe
import numpy as np,hashlib,time,sys,collections,re
R=P/'p4752';src=P.parent
if __name__=='__main__':
    check_write(R,16<<30);R.mkdir(exist_ok=True)
    lock=read(P/'p4751/verified.json')
    files={k:v for k,v in lock.items() if k.startswith('models')}
    for k in MODELS:
        model=MODELS[k]
        for f in [*model.glob('*.safetensors'),model/'tokenizer.json',model/'config.json']:
            assert str(f.relative_to(ROOT))in files
    for i,(k,v)in enumerate(files.items()):
        print(time.strftime('%T'),i+1,len(files),k,flush=True)
        assert sha(ROOT/k)==v
    for f in [P/'p4751/final.json',P/'p4660/pairs.json',P/'p4722/pairs.json',P/'p4563/material/local/bank.json',src/'research_models.py',src/'p4609_stream.py',src/'p4726_run.py',src/'p4747_run.py',src/'p4732_run.py']:
        files[str(f.relative_to(ROOT))]=sha(f)
    write(R/'verified.json',files)

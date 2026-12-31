"""Local only. Verify upstream files used in this atlas release."""
from p4761_panel import *
import csv
from pathlib import Path
prev=R
R=P/'p4762'
base=ROOT/'research/gpt5/native_atlas'
mmlu=ROOT/'data/lang_bench/raw/mmlu_test.parquet'
def table(n,k,which):
    with (P/f'p{n}'/f'{k}_{which}.csv').open(encoding='utf-8-sig')as fp:return list(csv.DictReader(fp))
def source():
    check_write(R,12<<30);R.mkdir(exist_ok=True)
    lock={p:h for p,h in read(prev/'verified.json').items()if p.startswith('models')}
    for n in [4732,4733,4752,4756,4757,4758,4761]:
        f=P/f'p{n}'/'final.json'
        lock[str(f.relative_to(ROOT))]=sha(f)
        for p,h in read(f)['sha256'].items():
            if p.endswith(('_units.csv','_heads.csv','_edges.csv','rows.json','README.md')) or (n in (4756,4757,4758) and p.endswith('.npz') and Path(p).stem.startswith(('pred','forecast'))):
                lock[p]=h
    for root in MODELS.values():
        for f in [*root.glob('*.safetensors'),root/'tokenizer.json',root/'config.json']:assert str(f.relative_to(ROOT))in lock
    for i,(p,h)in enumerate(lock.items()):
        if i%10==0 or i<30:print(time.strftime('%T'),i+1,len(lock),p,flush=True)
        assert sha(ROOT/p)==h,p
    for f in [mmlu,ROOT/'data/external/goodfire_neuron_atlas/README.md']:lock[str(f.relative_to(ROOT))]=sha(f)
    write(R/'verified.json',lock)
if __name__=='__main__':source()

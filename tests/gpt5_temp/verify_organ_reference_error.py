"""Recompute each archived reference margin and the resulting diagnostic counts."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
from plant_organ_b32_reference_margin import OUT, active_source, layers, lines, read, save

_,work=active_source()
rec=read(OUT/'conclusion.json')
rows=lines(OUT/'case_results.jsonl')
counts=Counter()
max_error=0.
with np.load(work/'answer-readouts.npz',allow_pickle=False) as data:
    order={k:i for i,k in enumerate(data['ids'].tolist())}
    raw=data['scores'][:,33]
    final=data['native']
for row in rows:
    i=order[row['case_id']]
    fit=rec['fits'][row['organ']]
    prior=np.array(fit['ymean'])
    calibrated=prior+fit['slope']*(raw[i]-fit['xmean'])
    for name,vector in [('raw',raw[i]),('prior',prior),('calibrated',calibrated),('final',final[i])]:
        inside=np.isin(layers.COLORS,row['refs'])
        value=np.max(vector[inside])-np.max(vector[~inside])
        max_error=max(max_error,abs(value-row['model'][name]['margin']))
        assert row['model'][name]['winner']==layers.COLORS[int(np.argmax(vector))]
        if row['organ']=='fruit' and not row['correct']:
            panel=row['mode']+'-'+str(row['frame'])+'-fruit'
            counts[(panel,name,'total')]+=1
            counts[(panel,name,'early_out')]+=int(value<0)
passed=0
for panel,cell in rec['panels'].items():
    if not panel.endswith('fruit'):
        continue
    for name in ('raw','calibrated'):
        n=counts[panel,name,'total']
        k=counts[panel,name,'early_out']
        p=min(1.,8*binomtest(k,n,.5,alternative='greater').pvalue)
        assert (n,k,p)==(cell['wrong'],cell['methods'][name]['early_wrong'],cell['methods'][name]['adjusted_p'])
        passed+=bool(n>=10 and k>n/2 and p<=.05)
assert max_error<1e-12 and (passed==8)==rec['broad_early_error']
out=dict(rows=len(rows),margins=len(rows)*4,max_error=float(max_error),passed=passed,conditions=8)
save(OUT/'verification.json',out)
print(out)

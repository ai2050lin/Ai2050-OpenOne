"""Paired projection effect on the unused name contrast. Resample by family, not by query."""
import csv,json,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent/'result/p4585'
with (root/'interference.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
def read(k):return np.array([float(q['plus'])for q in rows if q['module']==k]).reshape(26,2,12)
doc=json.loads((root/'panel.json').read_text(encoding='utf8'))
def disjoint(i):
    a,b=doc['examples'][i]
    return not set(a['token'][0]+b['token'][0])&set(a['token'][1]+b['token'][1])
def estimate(sel):
    a,b=read('B19D')[sel],read('guard')[sel]
    n=len(a);w=np.random.default_rng(4585).multinomial(n,np.full(n,1/n),5000)/n
    result={'pairs':n}
    for key,x in [('raw',a),('guard',b),('diff',b-a)]:
        y=x[:,:,3]-x[:,:,9]
        result[key]=dict(gap=float(y.mean()),positive=int((y>0).sum()),ci=np.quantile(w@y.mean(1),[.025,.975]).tolist())
    return result
j=doc['selected']
obj={'all':estimate(np.ones(26,bool)),'noOverlap':estimate([disjoint(i)for i in j]),'outside':estimate([all(not z['train']for z in doc['examples'][i])for i in j])}
print(obj)
(root/'alias.json').write_text(json.dumps(obj,indent=2),encoding='utf8')

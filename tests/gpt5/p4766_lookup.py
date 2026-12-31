"""Versioned lookup of native neurons, sign sources, activated rivals and matched contexts."""
import argparse,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
def read(f):return json.loads(f.read_text('utf8'))
def lookup(k,key,row=None,comparison=None):
    db=read(root/'research/gpt5/native_atlas/p4766'/f'{k}.json')
    ent=db['nodes'].get(key)or db['groups'].get(key)
    if not ent:raise KeyError(key)
    d=root/db['evidence']['root']
    card={a:db[a] for a in ['model','scope','run','parent','legend','verdict']}
    card[key]=ent
    if row is None:return card
    m=read(d/f'{k}.json')
    if not 0<=row<dict(qwen=1920,glm=10752,llama=1720)[k]:raise IndexError(row)
    if comparison is not None and comparison not in db['pairs']:raise KeyError(comparison)
    pairs={n:next((p for p in matches if row in p),None)for n,matches in db['pairs'].items() if comparison is None or comparison==n}
    card['pairs']=pairs
    ids=sorted({row,*[i for p in pairs.values()if p for i in p]})
    samples={}
    with (d/'case_results.jsonl').open(encoding='utf8')as f:
        for line in f:
            r=json.loads(line)
            if r['model']==k and r['row']in ids:samples[r['row']]=r
            if len(samples)==len(ids):break
    assert sorted(samples)==ids
    if k=='llama'and 'column'in ent:
        j=ent['column'];layer=key.split('/')[0][1:]
        for i in ids:
            name,b=('discovery',i)if i<448 else ('held_old',i-448)
            with np.load(d/k/(name+'.npz'))as z:
                val=z['raw'+layer][b,:,j];ap=z['applied'+layer][b,:,j]
                samples[i]['rawApplied']={arm:[float(u),float(v)]for arm,u,v in zip(db['arms'],val,ap)}
    elif k=='glm'and 'column'in ent:
        for i in ids:
            zpath=d if i<6656 else d/'extra'
            with np.load(zpath/k/(key.split('/')[0]+'.npz'))as z:
                samples[i]['states']={arm:{a:float(z[a][b,samples[i]['local'],ent['column']])for a in ['gate','up','z','applied']}for b,arm in enumerate(db['arms'])}
    elif 'column'in ent:
        j=ent['column']
        with np.load(d/k/(key.split('/')[0]+'.npz'))as z:
            v={a:z[a][:,ids,j]for a in ['gate','up','z','applied']}
        for q,i in enumerate(ids):
            samples[i]['states']={arm:{a:float(vals[b,q])for a,vals in v.items()}for b,arm in enumerate(db['arms'])}
        if k=='qwen':
            with np.load(d/k/'sources.npz')as src:
                for i in ids:
                    samples[i]['upTerms']={a:float(src[a][i,j]*src['B34_scale'][i,0])for a in src if a.endswith(('entry','attention','mlp'))}
                    samples[i]['includedHeads']={a:float(src[a][i,j]*src['B34_scale'][i,0])for a in src if a.endswith(('selected','control'))}
    card['cases']=list(samples.values());return card
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('key');p.add_argument('--row',type=int);p.add_argument('--comparison')
    a=p.parse_args();print(json.dumps(lookup(a.model,a.key,a.row,a.comparison),ensure_ascii=False,indent=2))

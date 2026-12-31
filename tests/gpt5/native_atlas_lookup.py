"""Look up an immutable native group / unit and a row. No GPU and no tokenizer necessary."""
import argparse,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
def lookup(k,key,row,version='p4763'):
    if version=='p4762':
        from p4762_lookup import lookup as previous
        return previous(k,key,row,version)
    if version!='p4763':raise SystemExit('Unknown atlas release')
    db=json.loads((root/f'research/gpt5/native_atlas/{version}/{k}.json').read_text('utf8'))
    if key not in db['groups'] and key not in db['nodes']:
        raise SystemExit('Not tested here. Use --release p4762 to inspect the original inventory.')
    card={a:db[a]for a in ['snapshot','run','scope','primary','groupVerdict','parent']}
    ent=db['nodes'].get(key) or db['groups'][key]
    card[key]=ent
    names={key,*ent.get('memberOf',[])}
    card['links']=[r for r in db['links']if names.intersection([r['source'],r['target']])]
    if row is not None:
        d=root/db['evidence']['root']
        with (d/'case_results.jsonl').open(encoding='utf8')as o:
            rec=next((q for q in map(json.loads,o)if q['model']==k and q['row']==row),None)
        if rec is None:raise SystemExit('No such record')
        card['case']=rec
        if 'column'in ent:
            import numpy as np
            with np.load(d/k/(key.split('/')[0]+'.npz'))as data:
                card['gate_up_z_applied']={name:[float(data[s][i,row,ent['column']])for s in ('gate','up','z','applied')]for i,name in enumerate(db['arms'])}
            with np.load(d/f'{k}_forecast.npz') as fc:
                pos=np.flatnonzero(fc['hold']==row)
                if len(pos):card['predictedZ']={a:float(fc[a][pos[0],ent['forecastColumn']]) for a in ['baseline','hs0','hs8','hs14']}
    return card
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',choices=['qwen','glm','llama']);p.add_argument('key')
    p.add_argument('--release',default='p4763');p.add_argument('--row',type=int)
    a=p.parse_args()
    print(json.dumps(lookup(a.model,a.key,a.row,a.release),ensure_ascii=False,indent=2))

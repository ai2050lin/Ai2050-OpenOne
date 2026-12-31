"""Retrieve model-specific native functions with paired prompts for the P4764 atlas."""
import json,argparse
from pathlib import Path
root=Path(__file__).resolve().parents[2]
def lookup(k,key,row=None,version='p4764',comparison=None):
    if version in ['p4762','p4763']:
        from native_atlas_lookup import lookup as earlier
        return earlier(k,key,row,version)
    if version!='p4764':raise SystemExit('Unknown release')
    db=json.loads((root/f'research/gpt5/native_atlas/{version}/{k}.json').read_text('utf8'))
    if comparison in ('extension','qualified') and comparison in db:
        db=db[comparison]
        comparison='conflict'
    ent=db['nodes'].get(key)or db['groups'].get(key)
    if not ent:raise SystemExit('Not tested here. Check p4762 or p4763.')
    card={a:db[a] for a in ['snapshot','run','scope','parent','verdict','legend']}
    card[key]=ent
    comp=comparison or db['primary']
    if comp not in db['pairs']:raise SystemExit('Unknown contrast: '+', '.join(db['pairs']))
    card['comparison']=comp
    card['summary']=db['summary'][comp]
    names={key,*ent.get('memberOf',[])}
    card['links']=[v for v in db['links']if names.intersection((v['source'],v['target']))]
    if row is not None:
        d=root/db['evidence']['root']
        pair=next((v for v in db['pairs'][comp] if row in v),None)
        card['pair']=pair;wanted=pair or [row];data={}
        with (d/'case_results.jsonl').open(encoding='utf8')as f:
            for rec in map(json.loads,f):
                if rec['model']==k and rec['row'] in wanted:
                    data[rec['row']]=rec
                    if len(data)==len(wanted):break
        if 'column'in ent:
            import numpy as np
            with np.load(d/k/(key.split('/')[0]+'.npz'))as record:
                trace={a:record[a] for a in ['gate','up','z','applied']}
                for i,r in data.items():
                    r['gate_up_z_applied']={a:[float(v[j,i,ent['column']])for v in trace.values()]for j,a in enumerate(db['arms'])}
        if not data:raise SystemExit('Missing sample')
        card['examples']=[data[i]for i in wanted]
    return card
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',choices=['qwen','glm','llama']);p.add_argument('key')
    p.add_argument('--release',default='p4764');p.add_argument('--row',type=int);p.add_argument('--comparison')
    a=p.parse_args();print(json.dumps(lookup(a.model,a.key,a.row,a.release,a.comparison),ensure_ascii=False,indent=2))

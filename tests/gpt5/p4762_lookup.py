"""Read a native card or group and optional exact intervention record without model loading."""
import json,argparse
from pathlib import Path
root=Path(__file__).resolve().parents[2]
def lookup(k,key,row,version):
    db=json.loads((root/f'research/gpt5/native_atlas/{version}/{k}.json').read_text('utf8'))
    result={s:db[s] for s in ['run','snapshot','position','step','scope','validation']}
    if key in db['groups']:
        result[key]=db['groups'][key];labels=[key]
    else:
        if key not in db['nodes']:raise SystemExit('No recorded node. Missing data do not imply inactivity.')
        result[key]=db['nodes'][key];labels=result[key]['memberOf'].copy()
        result['neighbors']=sorted((r for r in db['coAttribution'] if key in r[:2]),key=lambda a:-a[-1])[:10]
    result['links']=[{a:b for a,b in r.items() if a!='panels'}for r in db['links'] if r['source']in labels or r['target']in labels]
    if row is not None:
        d=root/db['evidence']['root']
        with (d/'case_results.jsonl').open(encoding='utf8')as f:
            r=next((v for v in map(json.loads,f) if v['model']==k and v['row']==row),None)
        if r is None:raise SystemExit('Unknown sample')
        result['case']=r
        if 'column' in result[key]:
            import numpy as np
            b=key.split('/')[0]
            with np.load(d/k/(b+'.npz'))as a:
                result['z_clean_headOff_control']=a['members'][:,row,result[key]['column']].tolist()
                if key in db['groups']['P4732.trio']['ids']:
                    j=db['groups']['P4732.trio']['ids'].index(key)
                    result['trio_gate_up_z']={u:a[u][0,row,j].item()for u in ['gate','up','z']}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('key')
    p.add_argument('--row',type=int);p.add_argument('--release',default='p4762')
    a=p.parse_args()
    print(json.dumps(lookup(a.model,a.key,a.row,a.release),ensure_ascii=False,indent=2))

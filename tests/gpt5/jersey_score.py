"""Frozen endpoints and exact verification of the original Qwen fields."""
import re
import shutil
import numpy as np
from jersey_colour import ROOT,MODEL,POSITIONS,ROLES,TARGET,read,save,lines,write_lines,file_sha
from unaided_pear_score import fp

LEXICON={w:w for w in ('yellow','green','pink','white','cyclamen','blue','black','red','orange','gray','brown','magenta','mauve','fuchsia','violet')}
LEXICON.update({'purple':'cyclamen','ciclamino':'cyclamen','cyclamen purple':'cyclamen','cyclamen pink':'cyclamen','cyclamen (purple)':'cyclamen','grey':'gray'})
LEXICON.update({w+'-coloured':v for w,v in list(LEXICON.items()) if ' ' not in w})
def normal(raw):return ' '.join(raw.strip().lower().strip('.! \t\r\n').split())
def answer(raw):return LEXICON.get(normal(raw))

def evaluate(rows):
    tab={(r['frame'],r['form'],r['race'],r['role']):r for r in rows}
    panels=[]
    for frame in (0,1):
        for form in (0,1):
            pairs=[];hits=0
            controls={c:{'correct':0,'unscored':0} for c in ('race','role','neither')}
            for role in ROLES:
                endpoints=[tab[frame,form,race,role] for race in ('tour','giro')]
                pairs.append(dict(role=role,expected=[e['expected'][0] for e in endpoints],raw=[e['output'] for e in endpoints],
                    correct=all(e['hit'] for e in endpoints),first_ids=[e['generated_ids'][0] for e in endpoints]))
                for e in endpoints:
                    hits+=int(e['hit']);race=e['race']
                    for kind,c in [('race',tab[frame,0,race,'none']),('role',tab[frame,form,'none',role]),('neither',tab[frame,0,'none','none'])]:
                        ok=c['eos'] and c['label'] is not None
                        controls[kind]['correct']+=int(ok and c['label'] in e['expected'])
                        controls[kind]['unscored']+=int(not ok)
            bounds={'race':2,'role':4,'neither':2}
            for c,stats in controls.items():
                stats['upper_with_missing']=min(stats['correct']+stats['unscored'],bounds[c])
            success=all(p['correct'] for p in pairs) and hits>max(bounds.values())
            panels.append(dict(frame=frame,form=form,hits=hits,pairs=pairs,controls=controls,bounds=bounds,passed=success))
    return dict(new=len(rows),natural_ends=sum(r['eos'] for r in rows),panels=panels,behaviour_passed=all(p['passed'] for p in panels),interventions=0,race_systems=2,garments=6)

def score(w,p):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(w/'questions.jsonl');meta=read(w/'native.json');assert meta['positions']==POSITIONS
    by={q['case_id']:q for q in qs};ans={a['case_id']:a for a in lines(w/'native-answers.jsonl')};results={}
    for name,sha in meta['files'].items():
        assert file_sha(w/name)==sha
        with np.load(w/name,allow_pickle=False) as arr:
            for i,key in enumerate(arr['ids'].tolist()):
                q=by[key];a=ans[key];ids=a['generated_ids'];end=a['eos']
                assert key not in results and tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
                assert end==(ids[-1] in meta['eos']) and tok.decode(ids[:-1] if end else ids,skip_special_tokens=False)==a['output']
                logits=fp(arr['logits'][i]);assert len(logits)==151936 and np.isfinite(logits).all() and int(logits.argmax())==ids[0]
                z=(fp(arr['before20'][i])+fp(arr['write20'][i])).view(np.uint32)
                assert z.shape==(4,5120) and np.array_equal(((z+0x7fff+((z>>16)&1))>>16).astype(np.uint16),arr['after20'][i])
                raw=a['output'];lab=answer(raw);exp=q['expected'];hit=bool(end and lab in exp) if exp else None
                terms=sorted({LEXICON[t] for t in re.findall(r'[a-z]+',raw.lower()) if t in LEXICON})
                near=exp==['cyclamen'] and lab in ('pink','violet','fuchsia','mauve','magenta')
                results[key]={k:q[k] for k in ('case_id','frame','form','race','role','stage','rank','expected','sites')}|a|dict(label=lab,hit=hit,terms=terms,
                    status='control' if not exp else 'truncated' if not end else 'hit' if hit else 'near' if near else 'unmapped' if lab is None else 'different',
                    file=name,row=i,ntokens=len(q['input_ids']))
    assert set(results)==set(ans)==set(by) and len(by)==42
    rows=[results[q['case_id']] for q in qs];write_lines(w/'case_results.jsonl',rows);save(w/'conclusion.json',evaluate(rows))
    save(w/'validation.json',dict(first_token_argmax=len(qs),b20_coordinates=len(qs)*4*5120,sites=POSITIONS,missing='Head channels, B39 G/U, later-step native fields and interventions not collected.'))
    roles={name:'native_field' for name in meta['files']}
    for n in ('history.json','material.json','registration.json','preflight.json','native.json'):roles[n]='reproducibility'
    for n in ('native-answers.jsonl','validation.json'):roles[n]='evidence'
    for n in p['analysis']['selection']['deps']:
        src=ROOT/n;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))

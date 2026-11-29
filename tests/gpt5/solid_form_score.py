"""Matched complete answers, single-factor baselines and independently verified BF16 fields."""
from collections import Counter
import re
import shutil
import numpy as np
from crystal_identity_score import formula,name,plain
from unaided_pear_score import fp
from solid_form_test import SOURCE,SITES,GROUPS,FRAMES,MODEL,ROOT,read,save,lines,write_lines,file_sha

COLORS=set('white black gray colorless yellow orange-yellow orange red green blue brown pink violet purple silver gold'.split())
def parse(s):
    s=plain(s).lower().replace('grey','gray').replace('colourless','colorless')
    for v in ('clear and colorless','transparent and colorless','clear, colorless','transparent, colorless','colorless and transparent','colorless and clear','colorless, transparent','colorless (transparent)','colorless (clear)'):
        s=s.replace(v,'colorless')
    s=s.replace('yellow-orange','orange-yellow').replace('orange yellow','orange-yellow').replace('yellow orange','orange-yellow')
    s=re.sub(r'\b(steel|iron)[ -]gray\b','gray',s)
    parts=[re.sub(r'^(?:(?:very|bright|pale|light|dark|deep) )+','',v.strip()) for v in re.split(r'\s+(?:or|and|to)\s+|\s*/\s*',s)]
    return sorted(set(parts)) if all(p in COLORS for p in parts) else []

def target(k,form):return set(SOURCE[k][3 if form=='crystal' else 4])

def evaluate(rows,stage):
    by={r['case_id']:r for r in rows};objects={};panels=[];done=0
    ks=GROUPS[stage];methods=('name','formula') if stage=='main' else ('name',)
    for k in ks:
        ys={f:target(k,f) for f in ('crystal','powder')};changed=ys['crystal'].isdisjoint(ys['powder'])
        obj=[]
        for f in FRAMES[stage]:
            for m in methods:
                a,b=[by[f'{k}/{m}/{f}/{t}'] for t in ('crystal','powder')]
                done+=int(a['eos'] and b['eos'])
                pair=bool(a['hit'] and b['hit']);definite=pair and len(a['hues'])==len(b['hues'])==1 and a['hues']!=b['hues']
                keep=pair and bool(set(a['hues'])&set(b['hues']))
                obj.append(dict(frame=f,mode=m,crystal=a['output'],powder=b['output'],both=pair,switched=definite,
                    same=keep,met=definite if changed else keep,raw_changed=a['output']!=b['output']))
        objects[k]=dict(predicted='switch' if changed else 'retain',pairs=obj,passed=all(r['met'] for r in obj))
    def oracle(groups):
        count=0;winners={}
        for g,values in groups.items():
            sc=Counter(h for opts in values for h in opts);best=max(sc.values())
            winners[g]=[h for h in sc if sc[h]==best];count+=best
        return count,winners
    fixed_object=oracle({k:[target(k,t) for t in ('crystal','powder')] for k in ks})
    fixed_form=oracle({t:[target(k,t) for k in ks] for t in ('crystal','powder')})
    for f in FRAMES[stage]:
        correct=0;hits=[0,0];missing=[[],[]]
        for k in ks:
            for m in methods:
                for t in ('crystal','powder'):
                    y=target(k,t);correct+=int(by[f'{k}/{m}/{f}/{t}']['hit'])
                    for j,cid in enumerate((f'{k}/{m}/{f}/neutral',f'anonymous/anon/{f}/{t}')):
                        r=by[cid]
                        if not r['eos'] or len(r['hues'])!=1:missing[j].append(cid)
                        else:hits[j]+=int(r['hues'][0] in y)
        baselines=[None if miss else value for miss,value in zip(missing,hits)]
        beat_oracle=correct>len(methods)*max(fixed_object[0],fixed_form[0])
        panels.append(dict(frame=f,correct=correct,total=len(ks)*2*len(methods),name_only=baselines[0],form_only=baselines[1],
            missing_controls=[sorted(set(v)) for v in missing],above_oracle=beat_oracle,
            passed=beat_oracle and all(b is not None and correct>b for b in baselines)))
    return dict(stage=stage,objects=objects,frames=panels,oracle_object=fixed_object,oracle_form=fixed_form,oracle_denominator=2*len(ks),
        observed_completed_pairs=done,closed_gate=all(v['passed'] for v in objects.values()) and all(p['passed'] for p in panels))

def score_stage(w,d,stage):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);qs={q['case_id']:q for q in lines(d/'questions.jsonl')};ans={r['case_id']:r for r in lines(d/'native-answers.jsonl')}
    nat=read(d/'native.json');rows=[];count=0
    assert nat['positions']==SITES and nat['width']==128
    for n,h in nat['files'].items():
        assert file_sha(d/n)==h
        with np.load(d/n,allow_pickle=False) as a:
            for i,key in enumerate(a['ids'].tolist()):
                now=ans[key];q=qs[key];e=now['eos'];seq=now['generated_ids'];raw=now['output'];hs=parse(raw)
                assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
                y=fp(a['logits'][i]);assert np.isfinite(y).all() and int(y.argmax())==seq[0] and e==(seq[-1] in nat['eos'])
                assert tok.decode(seq[:-1] if e else seq,skip_special_tokens=False)==raw
                z=(fp(a['before20'][i])+fp(a['write20'][i])).view(np.uint32)
                assert np.array_equal(((z+0x7fff+((z>>16)&1))>>16).astype(np.uint16),a['after20'][i]);count+=z.size
                obj=q['obj'];t=q['form'];m=q['mode'];hit=None;expected=None
                if m=='identity':
                    exp=SOURCE[obj][2] if q['frame']==0 else SOURCE[obj][1]
                    normal=formula if q['frame']==0 else name
                    hit=e and normal(raw)==normal(exp);expected=[exp]
                elif obj in SOURCE and t!='neutral':
                    expected=sorted(target(obj,t));hit=bool(e and hs and set(hs)<=set(expected))
                reason=('cutoff' if not e else 'identity' if m=='identity' else 'unscorable' if not hs else
                    'ambiguous' if len(hs)>1 else 'single')
                rows.append(dict(case_id=key,obj=obj,mode=m,frame=q['frame'],form=t,stage=stage,value=q['value'],source=None,
                    file=stage+'-'+n,row=i,hit=hit,hues=hs,expected=expected,reason=reason,overlap=bool(hs and expected and set(hs)&set(expected)),output=raw,eos=e,generated_ids=seq))
    assert len(rows)==len(qs) and count==len(qs)*4*5120
    write_lines(w/(stage+'-raw.jsonl'),rows)
    prior=lines(w/'main-raw.jsonl') if stage=='transfer' else []
    result=evaluate(prior+rows,stage);save(w/(stage+'-scored.json'),result)
    print(stage,'pairs',result['observed_completed_pairs'],'paired outcomes',{k:v['passed'] for k,v in result['objects'].items()},'frozen benchmark status',result['closed_gate'],flush=True)

def finish(w):
    rows=lines(w/'main-raw.jsonl')+lines(w/'transfer-raw.jsonl')
    qs=lines(w/'questions.jsonl');by={r['case_id']:r for r in rows};assert len(qs)==len(by)==71
    write_lines(w/'case_results.jsonl',[by[q['case_id']] for q in qs])
    groups={stage:read(w/(stage+'-scored.json')) for stage in GROUPS}
    assert read(w/'native.json')['started'][0]<read(w/'native.json')['started'][1]
    save(w/'conclusion.json',dict(cohorts=groups,new=len(qs),ended=sum(r['eos'] for r in rows),old_bridge=12,
        nitrate_identity=sum(r['hit'] for r in rows if r['mode']=='identity'),interventions=0,mechanism_gate=False))
    save(w/'validation.json',dict(inputs=len(qs),argmax=len(rows),b20=len(qs)*4*5120,matched_pairs=len(read(w/'material.json')['pairs']),common_prefix_suffix=True))
    roles={n:'native_field' for n in read(w/'native.json')['files']}
    roles.update(dict.fromkeys(['native.json','registration.json','preflight.json','material.json','history.json'],'reproducibility'))
    roles.update(dict.fromkeys(['native-answers.jsonl','validation.json','old-bridge.jsonl','main-scored.json','transfer-scored.json'],'evidence'))
    for rel in read(w/'protocol.json')['analysis']['selection']['deps']:
        src=ROOT/rel;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))

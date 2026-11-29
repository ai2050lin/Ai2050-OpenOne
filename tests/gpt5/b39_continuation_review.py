"""Report all measured arms, finite-panel bounds and observed autoregressive branches."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from b39_colour_continuation import D,R,ROOT,FILES,TITLE,read,rows,write_rows,save,file_sha
from b39_continuation_score import score

PAGE='物品原值-3D.html'
MAIN=('native/unit','native/unit_ctrl','native/decoy')
def compare(a,b):
    if not a or not b:return 'missing'
    if a['first']==b['first']:return 'identical_prefix'
    x,y=a['score'],b['score']
    if not (x['colour'] and y['colour']):return 'unresolved'
    if x['colour']!=y['colour']:return 'changed_colour'
    if x['token_step']!=y['token_step']:return 'same_colour_timing'
    return 'same_colour'

def bounds(count):
    return [count.get('changed_colour',0),sum(count.get(x,0) for x in ('changed_colour','unresolved','missing'))]

def paired_arms(cases):
    comparisons=[('native/unit','native/unit_ctrl'),('native/unit','native/decoy')]
    for regime,groups in [('overlap',('shared','green_only','gray_only','green_full','gray_full')),('dose',('shared','green_only','gray_only'))]:
        for group in groups:
            base=regime+'/'+group
            comparisons.extend((base,base+'/'+k) for k in ('rotate','control'))
            if regime=='overlap' and group.endswith('_only'):
                comparisons.append((base,base+'/opposite'))
    measures={}
    for treatment,control in comparisons:
        families={};direct=Counter();different=set()
        for q in cases:
            a,b=[q['arms'][k] for k in (treatment,control)]
            if not (a['matched'] and b['matched'] and a['verified'] and b['verified']):continue
            branches=q['branches']
            flag=compare(branches.get(a['branch']),branches.get(b['branch']))
            if flag=='missing':continue
            direct[flag]+=1
            def interval(v):
                return (int(v=='changed_colour'),int(v in ('changed_colour','unresolved')))
            if flag=='identical_prefix':
                lo,hi=0,0
            else:
                different.add(q['sense'])
                amin,amax=interval(a['outcome']);bmin,bmax=interval(b['outcome'])
                lo,hi=amin-bmax,amax-bmin
            families.setdefault(q['sense'],[]).append(dict(frame=q['frame'],case=q['case_id'],low=lo,high=hi,direct=flag))
        rngs=[[np.mean([v['low'] for v in rows]),np.mean([v['high'] for v in rows])] for rows in families.values()]
        # One vote per noun; intervals reflect ambiguous semantic labels on this finite panel.
        value=np.mean(rngs,axis=0).tolist() if rngs else None
        measures[treatment+' vs '+control]=dict(by_sense=families,direct=dict(direct),different_senses=len(different),
            n_senses=len(families),n_matched=sum(direct.values()),paired_incidence_difference_bounds=value)
    return measures

def evaluate():
    from transformers import AutoTokenizer
    from long_color_binding import MODEL
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=rows(D/'questions.jsonl');bs=rows(D/'branches.jsonl');first=read(D/'first-step.json')
    case_lookup={q['case_id']:q for q in qs}
    assert len(case_lookup)==len(qs)==len(first)==78
    by={};candidates=read(R/FILES['native'][0]/'frozen-candidates.json')
    readings=read(D/'manual-review.json')['entries'] if (D/'manual-review.json').exists() else {}
    reasons=Counter();lengths=Counter()
    for b in bs:
        q=case_lookup[b['case_id']];s=score(b['text'],b['ended'],q['noun'])
        assert b['ids'][0]==b['first'] and len(b['ids'])==len(b['steps'])+1
        assert all(ti==v[0] and v[1]>=v[3] for ti,v in zip(b['ids'][1:],b['steps']))
        assert b['ended'] or len(b['ids'])==32
        s['token_step']=next((i for i,v in enumerate(b['offsets']) if s['offset'] is not None and v>s['offset']),None)
        b['score']=s;key=(b['case_id'],b['first']);assert key not in by;by[key]=b
        b['reading']=readings.get(sha256((b['case_id']+'/'+str(b['first'])).encode()).hexdigest()[:12])
        reasons[s['state']]+=1;lengths['ended' if b['ended'] else 'censored']+=1
    cases=[];counts={};duplicates=[];vocab=set();view=[];paired=Counter();pairs=[];main_rows=[]
    with np.load(R/FILES['native'][0]/'heldout-native.npz') as raw:
        gua=raw['gua'];idx={v:i for i,v in enumerate(raw['ids'].tolist())}
    for q in qs:
        cid=q['case_id'];baseline=by.get((cid,q['arms']['native/native']['id']))
        corr={};arms={};local={};ver=first[cid]
        for name,target in q['arms'].items():
            a=ver['arms'][name]
            b=by.get((cid,a['top'])) if ver['exact'] and a['verified'] else None
            outcome=compare(baseline,b)
            if b:
                local[str(b['first'])]=b
                vocab.update(b['ids'])
                for _,_,runner,_ in b['steps']:vocab.add(runner)
            vocab.update((a['runner'],a['top']))
            corr[name]=outcome
            entry=dict(**a,matched=target['matched'],outcome=outcome,branch=str(b['first']) if b else None,missing=None if b else '本题首步身份或原值未过门',archived_doses=target['doses'])
            arms[name]=entry
            bucket=counts.setdefault(name,dict(all=Counter(),matched=Counter(),changed_senses=set(),by={},known_ref=Counter()))
            bucket['all'][outcome]+=1
            if target['matched']:
                bucket['matched'][outcome]+=1
                if outcome!='identical_prefix' and b:bucket['changed_senses'].add(q['sense'])
                bucket['by'].setdefault(f"{q['expected']}/{q['frame']}",Counter())[outcome]+=1
                if b and b['score']['colour']:bucket['known_ref']['agrees' if b['score']['colour']==q['expected'] else 'disagrees']+=1
            if outcome!='identical_prefix' and name in MAIN:
                main_rows.append(dict(case=cid,sense=q['sense'],arm=name,matched=target['matched'],outcome=outcome,
                    native=baseline['text'] if baseline else None,arm_text=b['text'] if b else None,native_score=baseline['score'] if baseline else None,arm_score=b['score'] if b else None,
                    native_ended=baseline['ended'] if baseline else None,arm_ended=b['ended'] if b else None))
        # Direct treatment-versus-rotation pairing is distinct from comparing separate incidences vs native.
        own,rot=q['arms']['native/unit'],q['arms']['native/unit_ctrl']
        a,b=[by.get((cid,r['id'])) for r in (own,rot)]
        if own['matched'] and rot['matched']:
            effect=compare(a,b);paired[effect]+=1
            pairs.append(dict(case=cid,sense=q['sense'],outcome=effect))
        units=[[u,*map(float,line)] for u,line in zip(candidates[q['expected']]['units'],gua[idx[cid]])]
        cases.append(dict(case_id=cid,noun=q['noun'],sense=q['sense'],frame=q['frame'],prompt=q['prompt'],input_ids=q['input_ids'],expected=q['expected'],reference=q['reference'],
            parents=q['parents'],baseline=baseline['text'] if baseline else None,baseline_ended=baseline['ended'] if baseline else None,
            branches={k:{field:b[field] for field in ('first','text','ended','ids','pieces','steps','score','reading')} for k,b in local.items()},
            arms=arms,excluded=q['excluded'],units=units))
    for bag in counts.values():
        bag['changed_senses']=sorted(bag['changed_senses']);bag['bounds']=bounds(bag['matched'])
    active=read(D/'capture.json')
    strict=Counter('affirmative' if b['score']['strict_full']['value'] else b['score']['strict_full']['reason'] for b in bs)
    ordinary=[by[(q['case_id'],q['arms']['native/native']['id'])] for q in qs if (q['case_id'],q['arms']['native/native']['id']) in by]
    base_ref=sum(b['score']['colour']==case_lookup[b['case_id']]['expected'] for b in ordinary)
    res=dict(run=active['run'],cases=len(cases),senses=len({q['sense'] for q in qs}),branches=len(bs),capture=active,matched_comparison=paired,
        direct_bounds=bounds(paired),direct_changed_senses=sorted({r['sense'] for r in pairs if r['outcome'] not in ('identical_prefix','missing')}),
        branches_by_state=reasons,strict_eos=strict,natural_first_clause=Counter(b['score']['state'] for b in ordinary),natural_agrees_photo_mode=base_ref,
        counts=counts,scope='Exposed original continuations, no claim of population effect or weight storage')
    write_rows(D/'case_results.jsonl',cases);write_rows(D/'discordances.jsonl',main_rows)
    save(D/'direct-comparison.json',pairs);save(D/'paired-arms.json',paired_arms(cases));save(D/'conclusion.json',res)
    checks=dict(exact_native=sum(v['exact'] for v in first.values()),arm_count=sum(len(v['arms']) for v in first.values()),
        verified=sum(a['verified'] for v in first.values() for a in v['arms'].values()),missing_earlier_head=sum(len(q['excluded']) for q in qs),
        max_saved_score_error=max(a['score_error'] for v in first.values() for a in v['arms'].values()),
        max_saved_dose_error=max(abs(a['dose']-a['archived_dose']) for v in first.values() for a in v['arms'].values() if a['dose'] is not None),
        native_table='whole B39 A, prewrite and output are bitwise equal to parent at same position',branch_identity=all(q['arms']['native/native']['id']==q['arms']['native/physical']['id'] for q in qs))
    save(D/'validation.json',checks)
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=bool(r['branches'])) for r in cases])
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=dict(cases=cases,tokens={str(i):tok.decode([i],skip_special_tokens=False) for i in sorted(vocab)})
    template=Path(__file__).with_name('b39_continuation_view.html').read_text('utf8')
    (D/PAGE).write_text(template.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(D/'view-check.json',dict(page=PAGE,n=len(cases),examples=[q['case_id'] for q in cases if q['noun'] in ('hill','gravel')]))
    print(checks,dict(paired),dict(reasons),dict(strict),flush=True)

if __name__=='__main__':
    evaluate()

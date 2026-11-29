"""Merge exact archived BF16 rows and score the frozen, prospective comparisons."""
from collections import Counter, defaultdict
import shutil
import numpy as np
from jersey_country import ROOT,MODEL,REGISTRIES,COUNTRY,TARGET,previous,read,save,lines,write_lines,file_sha
from jersey_score import answer,normal
from unaided_pear_score import fp

def classify(raw):
    if normal(raw) in ('light blue','azure','sky blue'):return 'blue'
    return answer(raw)

def oracle(cases,factor):
    groups=defaultdict(Counter)
    for race,role in cases:groups[factor(race,role)][TARGET[race][role]]+=1
    return sum(max(v.values()) for v in groups.values())

def evaluate(rows):
    by={(r['race'],r['role'],r['form']):r for r in rows}
    cases=[(r,k) for r in COUNTRY for k in previous.ROLES]
    panels=[]
    for f in (0,1):
        def item(r,k):return by[r,k,0 if k=='none' else f]
        def hit(r,k,ref):return bool(item(r,k)['eos'] and item(r,k)['comparison_colour']==ref)
        def section(subset):
            return {'n':len(subset),'named':sum(item(r,k)['hit'] for r,k in subset),
                'controls':{tag:dict(hits=sum(hit(*source(r,k),TARGET[r][k]) for r,k in subset),
                     missing=sum(not item(*source(r,k))['eos'] or item(*source(r,k))['comparison_colour'] is None for r,k in subset),bound=oracle(subset,source))
                    for tag,source in [('country_role',lambda r,k:(COUNTRY[r],k)),('country',lambda r,k:(COUNTRY[r],'none')),('event',lambda r,k:(r,'none')),('role',lambda r,k:('none',k)),('neither',lambda r,k:('none','none'))]}}
        italy=section([v for v in cases if COUNTRY[v[0]]=='italy'])
        pairs=[]
        for role in previous.ROLES:
            rr=[item(r,role) for r in ('giro','tirreno')]
            pairs.append(dict(role=role,raw=[r['output'] for r in rr],correct=all(r['hit'] for r in rr),raw_changed=rr[0]['output']!=rr[1]['output'],
                colour_changed=all(r['comparison_colour'] for r in rr) and rr[0]['comparison_colour']!=rr[1]['comparison_colour'],country=item('italy',role)['output']))
        prospective={race:[item(race,k)['hit'] for k in previous.ROLES] for race in ('tirreno','vuelta')}
        delta=hit('tirreno','gc','blue') and not hit('italy','gc','blue')
        panels.append(dict(form=f,all=section(cases),italy=italy,pairs=pairs,prospective=prospective,tirreno_gc_gain=delta,
            joint=all(r['correct'] for r in pairs) and italy['named']>italy['controls']['country_role']['bound']))
    return dict(panels=panels,italy_pass=all(p['joint'] for p in panels),specific_gc_pass=all(p['tirreno_gc_gain'] for p in panels),
        transfer_pass=all(all(p['prospective']['vuelta']) for p in panels),tirreno_pass=all(all(p['prospective']['tirreno']) for p in panels),
        new=35,reused=21,natural_new=sum(r['eos'] for r in rows if not r['source_run']),natural_reused=sum(r['eos'] for r in rows if r['source_run']),interventions=0)

def registry(h):
    index={}
    for dataset in REGISTRIES:
        entry=h['archives'][dataset];folder=ROOT/entry['work']
        assert all(file_sha(folder/n)==sha for n,sha in entry['hashes'].items())
        result=read(folder/'conclusion.json');rows=lines(folder/'case_results.jsonl')
        sample_ids=[]
        if dataset=='crystal_component_cross_v1':
            sample_ids=[r['case_id'] for r in rows if r['obj'] in ('copper','cuo') and r['hit'] and ('/name/' in r['case_id'] or '/formula/' in r['case_id']) and '/id/' not in r['case_id']]
            assert len(sample_ids)==8
            limit='One copper-compound contrast; formula and name are repeated representations, constituent cues remain. Source rectangle gate failed.'
        elif dataset=='powder_full_name_v1':
            sample_ids=[r['case_id'] for r in rows if r['obj']=='copper' and r['arm']=='B' and r['hit']]
            limit='Copper solids overlap prior copper system; full-name repair gate failed across materials.'
        elif dataset=='photo_colour_native_coverage_v1':
            limit='39 previously examined ordinary nouns; group interventions and one-token responses, no qualifying independent alias-pair evidence.'
        elif dataset=='dual_name_identity_colour_v1':
            limit='Source join and family capacity kept separate from predictive evidence; consult domain-level acceptance and unmatched true names.'
        elif dataset=='flickr_artifact_alias_capacity_v1':
            limit='Evidence of referent agreement in descriptions; failed material gate, no model runs to identify a recalled attribute.'
        else:
            limit='Historical completion audit: distinguish replayable flag answers from close-identity comparisons. Repeated flags and image instances are not new families.'
        examples=[{k:r[k] for k in ('case_id','output','hit') if k in r} for r in rows if r['case_id'] in sample_ids]
        index[dataset]=dict(run=entry['run'],receipt=entry['receipt'],hashes=entry['hashes'],review=entry['review'],examples=examples,source_limits=limit,
            existing_summary={k:result[k] for k in ('gate','repair_gate','control_gate','pass_both','domains','panels','flag_complete','photo_complete','independent_rectangles','new_forwards') if k in result and (k!='panels' or dataset=='flickr_artifact_alias_capacity_v1')})
    return dict(sources=index,scope='Six specifically checked, previously open records. No new model subjects. All six scientific reviews are recorded separately. No independent pair promoted in this audit.')

def collect_results(w,d,p,qs):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    history=read(w/'history.json');parent=history['parent'];old=ROOT/parent['work']
    assert all(file_sha(old/n)==h for n,h in parent['hashes'].items())
    meta=read(d/'native.json');parent_meta=read(old/'native.json')
    assert all(meta[k]==parent_meta[k] for k in ('positions','width','eos','start','weights'))
    parent_qs={q['case_id']:q for q in lines(old/'questions.jsonl')}
    parent_results={r['case_id']:r for r in lines(old/'case_results.jsonl')}
    keys={q['case_id']:q for q in qs}; selected={k for k,q in keys.items() if q['source_run']}
    ans={r['case_id']:r for r in lines(old/'native-answers.jsonl') if r['case_id'] in selected}
    ans.update({r['case_id']:r for r in lines(d/'native-answers.jsonl')})
    shards={}; results={};origins={}
    for prefix,folder,m in [('old',old,parent_meta),('new',d,meta)]:
        for name,sha in m['files'].items():
            src=folder/name;dest=w/(prefix+'-'+name);assert file_sha(src)==sha
            with np.load(src,allow_pickle=False) as a:
                indices=[j for j,key in enumerate(a['ids'].tolist()) if key in keys]
                if not indices:continue
                if prefix=='old':
                    np.savez_compressed(dest,**{n:a[n][indices] for n in a.files})
                    with np.load(dest,allow_pickle=False) as copy:
                        assert all(np.array_equal(copy[n],a[n][indices]) for n in a.files)
                for i,j in enumerate(indices):
                    key=str(a['ids'][j]);q=keys[key];r=ans[key];oldrow=key in selected
                    assert oldrow==(prefix=='old') and key not in results
                    ids=r['generated_ids'];end=r['eos'];raw=r['output']
                    assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids'] and tok.decode(ids[:-1] if end else ids,skip_special_tokens=False)==raw and end==(ids[-1] in m['eos'])
                    logits=fp(a['logits'][j]);assert len(logits)==151936 and np.isfinite(logits).all() and int(logits.argmax())==ids[0]
                    z=(fp(a['before20'][j])+fp(a['write20'][j])).view(np.uint32)
                    assert z.shape==(4,5120) and np.array_equal(((z+0x7fff+((z>>16)&1))>>16).astype(np.uint16),a['after20'][j])
                    expected=q['expected'];label=classify(raw)
                    hit=bool(end and label in expected) if expected else None
                    if oldrow:
                        o=parent_results[key]
                        assert q['source_run']==parent['run'] and all(q[k]==parent_qs[key][k] for k in ('prompt','actual_input','input_ids','sites'))
                        assert (name,j,hit,raw,expected)==(o['file'],o['row'],o['hit'],o['output'],o['expected'])
                        origins[key]=dict(run=parent['run'],file=name,sha=sha,row=j)
                    results[key]={k:q[k] for k in ('case_id','race','role','rank','form','frame','expected','sites','source_run')}|r|dict(comparison_colour=label,hit=hit,
                        file=dest.name,row=i,partial=bool(expected==['cyclamen'] and label in ('magenta','fuchsia','mauve','violet','pink')))
            if prefix=='new':shutil.copyfile(src,dest)
            shards[dest.name]=file_sha(dest)
    assert set(results)==set(keys)==set(ans) and len(origins)==21
    output=[results[q['case_id']] for q in qs];write_lines(w/'case_results.jsonl',output);write_lines(w/'native-answers.jsonl',[ans[q['case_id']] for q in qs])
    save(w/'native.json',dict(files=shards,positions=meta['positions'],eos=meta['eos'],width=meta['width'],weights=meta['weights']))
    save(w/'source-rows.json',origins);save(w/'open-family-index.json',registry(history));save(w/'conclusion.json',evaluate(output))
    save(w/'validation.json',dict(exact_parent_rows=21,all_logits_first_token=56,b20_coordinates=56*4*5120))
    roles={n:'native_field' for n in shards}
    for n in ('history.json','registration.json','material.json','preflight.json','native.json'):roles[n]='reproducibility'
    for n in ('source-rows.json','open-family-index.json','native-answers.jsonl','validation.json'):roles[n]='evidence'
    for rel in p['analysis']['selection']['deps']:
        src=ROOT/rel;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))

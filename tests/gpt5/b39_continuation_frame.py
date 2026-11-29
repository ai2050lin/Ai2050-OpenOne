"""Bind each first-token branch to its original native identity and matching controls."""
import re
from b39_colour_continuation import D, R, FILES, read, rows, file_sha
from unaided_colour_answer_parser import TOKENS

def compare_dose(d,arm):
    key,_,kind=arm.partition('/')
    if key not in d:
        return True
    vals=d[key]
    ref=vals['edit']
    if ref<.01:
        return False
    return (not kind or .9<=vals[kind]/ref<=1.1) and (kind not in ('control','opposite') or .5<=vals[kind+'_raw']/ref<=2)

def frame():
    meta=read(D/'history.json')['parents']
    folders={k:R/v[0] for k,v in FILES.items()}
    for k,files in [('native',['frozen-candidates.json','heldout-native.npz']),('overlap',['historical-native.npz']),('dose',['historical-native.npz'])]:
        for f in files:
            assert file_sha(folders[k]/f)==meta[k]['files'][f]
    native=folders['native']
    src_q={q['case_id']:q for q in rows(native/'questions.jsonl')}
    rr={q['case_id']:q for q in rows(native/'case_results.jsonl') if q.get('restored')}
    assert len(rr)==78
    other={}
    for k in ('dose','overlap'):
        f=folders[k]
        qq={q['case_id']:q for q in rows(f/'questions.jsonl') if q.get('stage')=='historical'}
        other[k]={}
        for r in rows(f/'case_results.jsonl'):
            if r['case_id'] in qq:
                other[k][(r['family_id'],r['frame'])]=(qq[r['case_id']],r)
        assert len(other[k])==78
    labels=read(native/'conclusion.json')['arms'];questions=[]
    for cid,r in rr.items():
        q=src_q[cid];color=q['expected'];arms={};excluded={}
        assert not re.search(TOKENS,q['prompt'],re.I) and not q['lexical']
        for name,top,scores in zip(labels,r['top'],r['scores']):
            item=dict(id=top,scores=scores)
            if name not in ('native','physical','unit','unit_ctrl','decoy'):
                excluded[name]=dict(**item,reason='contains B29 head change before later prefix keys/values; outside B39-only target')
                continue
            pair=r['doses'].get('decoy' if name=='decoy' else 'unit')
            ok=name in ('native','physical') or (pair[0]>=.01 and .9<=pair[1]/pair[0]<=1.1)
            arms['native/'+name]=dict(**item,matched=ok,doses=None if name in ('native','physical') else pair)
        sources={'native':cid}
        for k,mapping in other.items():
            oq,o=mapping[q['family_id'],q['frame']]
            assert oq['input_ids']==q['input_ids'] and oq['prompt']==r['input']==q['prompt']==o['input']
            assert o['expected']==color and o['restored'] and o['top']==r['top'][0]
            sources[k]=o['case_id']
            for name,rec in o['arms'].items():
                if k=='overlap':
                    ok=compare_dose(o['doses'],name);doses=o['doses'].get(name.split('/')[0])
                else:
                    ok=name in ('native','physical') or o['matched']
                    doses={'target':o['budget'],'actual':o['actual_doses'].get(name),'gamma':o['coefficients'].get(name)}
                arms[k+'/'+name]=dict(id=rec['top'],scores=rec['scores'],matched=bool(ok),doses=doses)
        questions.append(dict(case_id=cid,noun=q['noun'],sense=q['family_id'],frame=q['frame'],prompt=q['prompt'],input_ids=q['input_ids'],span=q['span'],expected=color,reference=q['label'],parents=sources,arms=arms,excluded=excluded))
    assert len({v['sense'] for v in questions})==39 and len({v['prompt'] for v in questions})==78
    # Only inspect generation metadata and known, open naming cohorts; do not open locked prompts.
    previous={}
    for sub in ('real_object_color_atlas_v1','unaided_name_colour_memory_v1','unaided_colour_shape_request_v1','photo_colour_native_coverage_v1','photo_colour_random_readout_v1',*[v[0] for v in FILES.values()]):
        w=R/sub
        if not (w/'questions.jsonl').exists():
            continue
        pp=w/'protocol.json'
        if not pp.exists(): pp=w/'plan.json'
        g=read(pp)['acquisition']['generation'] if pp.exists() else {}
        known={v['prompt'].encode():v for v in questions}
        ids=set()
        with (w/'questions.jsonl').open('rb') as f:
            for line in f:
                if not any(s in line for s in known):
                    continue
                old=__import__('json').loads(line);present=known.get(old.get('prompt','').encode())
                if present and old.get('input_ids')==present['input_ids']:
                    ids.add(present['case_id'])
        previous[sub]=dict(exact_inputs=len(ids),generation=g)
        if ids and pp.exists() and max(g.get('greedy_steps',0),g.get('max_new_tokens',0))>1:
            raise RuntimeError('Found an existing continuation acquisition; compare per-case endpoint and reuse before proceeding: '+sub)
    return questions,dict(n=78,regimens=list(FILES),checks=previous,parents=meta,distinct_prompt_first=sum(len({a['id'] for a in v['arms'].values()}) for v in questions),boundary='B29-dependent conditions listed as missing; verified archival first IDs reused; new greedy data begin at token 2.')

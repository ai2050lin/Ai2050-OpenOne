"""Compare full and split identifiers with native old and new inputs kept distinct."""
from collections import defaultdict,Counter
import shutil
import numpy as np
from powder_name import ROOT,MODEL,REF,GROUPS,FRAMES,SITES,read,save,lines,write_lines,file_sha
from hydration_score import parse,target
from unaided_pear_score import fp

def joint(k,a,b):
    if not a['hit'] or not b['hit']:return False
    if target(k,'0').isdisjoint(target(k,REF[k][3])):
        return len(a['hues'])==len(b['hues'])==1 and a['hues']!=b['hues']
    return bool(set(a['hues'])&set(b['hues']))

def evaluate(rows,material,controls):
    by={r['case_id']:r for r in rows};cells=[];salt_stats={};frames=[]
    for cell in material['panel']:
        k,f,n=cell['salt'],cell['frame'],cell['count'];a,b,c,d=[by[cell[x]] for x in 'ABCD']
        d_ok=d['eos'] and len(d['hues'])==1
        num=controls[material['number_control'][f'{f}/{n}']]
        num_ok=num['eos'] and len(num['hues'])==1
        comparisons={}
        for l,r in (('C','A'),('B','C'),('B','D'),('B','A')):
            x,y=by[cell[l]],by[cell[r]]
            comparisons[l+r]=dict(raw_changed=x['output']!=y['output'],first_changed=x['generated_ids'][0]!=y['generated_ids'][0],
                token_delta=x['ntokens']-y['ntokens'],site_deltas=[u-v for u,v in zip(x['sites'],y['sites'])])
        cells.append(cell|dict(hits={x:by[cell[x]]['hit'] for x in 'ABC'},d_hit=d['hues'][0] in target(k,n) if d_ok else None,
            number_hit=num['hues'][0] in target(k,n) if num_ok else None,number_case=num['case_id'],comparisons=comparisons))
    for stage,keys in GROUPS.items():
        for k in keys:
            subset=[c for c in cells if c['salt']==k];pairs={}
            for f in FRAMES[stage]:
                dry,wet=[next(c for c in subset if c['count']==n and c['frame']==f) for n in ('0',REF[k][3])]
                pairs[str(f)]={arm:joint(k,by[dry[arm]],by[wet[arm]]) for arm in 'ABC'}
            hits={a:sum(c['hits'][a] for c in subset) for a in 'ABC'}
            repairs={a:sum(c['hits'][a] and not c['hits']['A'] for c in subset) for a in 'BC'}
            losses={a:sum(not c['hits'][a] and c['hits']['A'] for c in subset) for a in 'BC'}
            should_switch=target(k,'0').isdisjoint(target(k,REF[k][3]))
            ok=all(p[a] for p in pairs.values() for a in 'BC') and not any(losses.values()) and (not should_switch or all(repairs.values()))
            salt_stats[k]=dict(hits=hits,pairs=pairs,repairs=repairs,losses=losses,passed=ok)
        for f in FRAMES[stage]:
            rows_at=[c for c in cells if c['stage']==stage and c['frame']==f]
            assert len(rows_at)==4
            def upper(groups):
                return sum(max(Counter(h for c in g for h in target(c['salt'],c['count'])).values()) for g in groups)
            bounds=[upper([[c for c in rows_at if c['salt']==k] for k in keys]),
                    upper([[c for c in rows_at if c['count']==n] for n in ('0',REF[keys[0]][3])])]
            empirical=[sum(c[h] for c in rows_at) if all(c[h] is not None for c in rows_at) else None for h in ('d_hit','number_hit')]
            scores={a:sum(c['hits'][a] for c in rows_at) for a in 'ABC'}
            gate=all(v is not None for v in empirical) and min(scores[a] for a in 'BC')>max(bounds+empirical)
            frames.append(dict(stage=stage,frame=f,hits=scores,oracle=bounds,empirical=empirical,passed=gate))
    return dict(cells=cells,salts=salt_stats,frames=frames,repair_gate=all(v['passed'] for v in salt_stats.values()),control_gate=all(v['passed'] for v in frames))

def verify_and_score(w,d,qs,plan):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    material=read(w/'material.json');rid=material['base_run'];source=read(w/'history.json')['parents'][rid];old=ROOT/source['work']
    assert all(file_sha(old/n)==h for n,h in source['hashes'].items())
    oldplan=read(old/'protocol.json')['acquisition']
    assert all(plan['acquisition'][k]==oldplan[k] for k in ('model_snapshot','tokenizer_sha256','precision','generation','capture'))
    old_results={r['case_id']:r for r in lines(old/'case_results.jsonl')}
    old_qs={q['case_id']:q for q in lines(old/'questions.jsonl')}
    ans={r['case_id']:r for r in lines(old/'native-answers.jsonl') if r['case_id'] in {q['case_id'] for q in qs if q['source_run']}}
    fresh=lines(d/'native-answers.jsonl');ans.update({r['case_id']:r for r in fresh})
    meta=read(d/'native.json');assert meta['positions']==SITES and meta['width']==128
    files={};prov={};locations={};groups=defaultdict(list)
    for q in qs:
        k=q['case_id']
        if q['source_run']:
            assert q['source_run']==rid and all(q[a]==old_qs[k][a] for a in ('prompt','actual_input','input_ids','sites'))
            groups[old_results[k]['file']].append((k,old_results[k]['row']))
    for n,selected in groups.items():
        dest='archive-'+n
        with np.load(old/n,allow_pickle=False) as a:
            ix=[index for key,index in selected];assert a['ids'][ix].tolist()==[k for k,i in selected]
            np.savez_compressed(w/dest,**{key:a[key][ix] for key in a.files})
            with np.load(w/dest,allow_pickle=False) as chk:assert all(np.array_equal(a[key][ix],chk[key]) for key in a.files)
        for j,(k,idx) in enumerate(selected):
            locations[k]=(dest,j);prov[k]=dict(run=rid,file=n,row=idx,sha256=source['hashes'][n])
        files[dest]=file_sha(w/dest)
    for n,h in meta['files'].items():
        path=d/n;dest='new-'+n;assert file_sha(path)==h and not (w/dest).exists()
        with np.load(path,allow_pickle=False) as a:
            for i,k in enumerate(a['ids'].tolist()):locations[k]=(dest,i)
        path.rename(w/dest);files[dest]=h
    assert len(ans)==len(locations)==len(qs)==56 and len(prov)==24
    by={q['case_id']:q for q in qs};rows={}
    for n in files:
        with np.load(w/n,allow_pickle=False) as a:
            for i,k in enumerate(a['ids'].tolist()):
                assert locations[k]==(n,i);q=by[k];r=ans[k];ids=r['generated_ids'];e=r['eos'];raw=r['output']
                assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids'] and tok.decode(ids[:-1] if e else ids,skip_special_tokens=False)==raw
                logits=fp(a['logits'][i]);assert len(logits)==151936 and np.isfinite(logits).all() and int(logits.argmax())==ids[0] and e==(ids[-1] in meta['eos'])
                z=(fp(a['before20'][i])+fp(a['write20'][i])).view(np.uint32)
                assert z.shape==(4,5120) and np.array_equal(((z+0x7fff+((z>>16)&1))>>16).astype(np.uint16),a['after20'][i])
                ref=sorted(target(q['obj'],q['count'])) if q['arm']!='D' else None
                hues=parse(raw);ok=bool(e and hues and set(hues)<=set(ref)) if ref else None
                if k in prov:assert (ref,ok,hues,raw)==tuple(old_results[k][x] for x in ('expected','hit','hues','output'))
                rows[k]={key:q[key] for key in ('case_id','obj','mode','arm','stage','frame','count','number_field','value','sites','source_run')}|r|dict(expected=ref,hues=hues,hit=ok,ntokens=len(q['input_ids']),file=n,row=i)
    ordered=[rows[q['case_id']] for q in qs];write_lines(w/'case_results.jsonl',ordered);write_lines(w/'native-answers.jsonl',[ans[q['case_id']] for q in qs])
    controls={k:old_results[k] for k in set(material['number_control'].values())}
    summary=evaluate(ordered,material,controls);save(w/'conclusion.json',summary|dict(new=32,reused=24,ended_new=sum(r['eos'] for r in fresh),ended=sum(r['eos'] for r in ordered),interventions=0))
    save(w/'provenance.json',dict(old=prov,number_controls=controls,parent_receipt=source['receipt']))
    save(w/'native.json',dict(files=files,positions=SITES,width=128,eos=meta['eos']));shutil.copyfile(d/'native.json',w/'new-native.json')
    save(w/'validation.json',dict(argmax=56,same_source_rows=24,coordinates=56*4*5120,compositions=8,salts=4))
    roles={n:'native_field' for n in files}
    for name in ('history.json','material.json','registration.json','preflight.json','native.json','new-native.json'):roles[name]='reproducibility'
    for name in ('native-answers.jsonl','provenance.json','validation.json'):roles[name]='evidence'
    for rel in plan['analysis']['selection']['deps']:
        src=ROOT/rel;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in roles.items()]))

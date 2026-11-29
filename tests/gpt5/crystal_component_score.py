"""Verify every token and retained site, then compare empirical and oracle baselines."""
from collections import Counter
from pathlib import Path
import shutil
import numpy as np
from crystal_component_cross import CELLS,ION,MATERIAL,OLD,ROOT,MODEL,read,save,file_sha,lines,write_lines,digest
from crystal_identity_score import color,formula,name,plain
from unaided_pear_score import fp

def references(k):
    if k=='cuo':return {'black','gray'}
    return set(MATERIAL[k]['hues'])

def annotate(w):
    old={r['case_id']:r for r in lines(OLD/'case_results.jsonl')}
    card=[]
    for q in old.values():
        m=q['mode']; raw=q['output'];key=q['case_id']
        if m in ('name','formula'):
            if q['hit']:tag='原范围命中'
            elif raw.casefold().strip('.') in ('purple-black','yellow-orange','light greenish-yellow'):tag='带另一色调，超出冻结范围'
            elif ' or ' in raw.casefold():tag='含参照且保留另一可能'
            elif q['obj']=='magnesium' and color(raw)=='white':tag='答词符合白色粉末，与题定单晶参照冲突'
            else:tag='其他未命中'
        elif m=='class' and raw.lower().startswith('usually'):tag='类别回答超出原对照词表'
        else:continue
        card.append(dict(mask=digest([key,'appearance-audit-v1'])[:14],reference=MATERIAL[q['obj']]['hues'] if q['obj'] in MATERIAL else [],answer=raw,description=tag,case_id=key))
    write_lines(w/'description-key.jsonl',card)
    write_lines(w/'description-blind.jsonl',[{k:v for k,v in r.items() if k in ('mask','reference','answer')} for r in sorted(card,key=lambda x:x['mask'])])
    return dict(Counter(v['description'] for v in card))

def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(w/'panel.jsonl');by={}
    oldcases={r['case_id']:r for r in lines(OLD/'case_results.jsonl')}
    count=0
    for directory,reuse in [(OLD,True),(w,False)]:
        answers={r['case_id']:r for r in lines(directory/'native-answers.jsonl')}
        inputs={q['case_id']:q for q in lines(directory/'questions.jsonl')}
        nat=read(directory/'native.json')
        for fn,h in nat['files'].items():
            assert file_sha(directory/fn)==h
            with np.load(directory/fn,allow_pickle=False) as a:
                for i,key in enumerate(a['ids'].tolist()):
                    q=next(z for z in qs if z['case_id']==key and bool(z['reuse'])==reuse)
                    r=answers[key];raw=r['output'];seq=r['generated_ids'];e=r['eos'];m=q['mode'];obj=q['obj']
                    assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']==inputs[key]['input_ids'] and q['sites']==inputs[key]['sites']
                    assert int(fp(a['logits'][i]).argmax())==seq[0] and e==(seq[-1] in nat['eos']) and tok.decode(seq[:-1] if e else seq,skip_special_tokens=False)==raw
                    v=(fp(a['before20'][i])+fp(a['write20'][i])).view(np.uint32)
                    assert np.array_equal(((v+0x7fff+((v>>16)&1))>>16).astype(np.uint16),a['after20'][i]);count+=v.size
                    val=color(raw);hit=None
                    if obj=='blank':hit=plain(raw).lower()=='unknown'
                    elif m=='id-name':hit=formula(raw)==formula(MATERIAL[obj]['formula'])
                    elif m=='id-formula':hit=name(raw) in [name(s) for s in [MATERIAL[obj]['name'],*MATERIAL[obj]['aliases']]]
                    elif m in ('name','formula'):hit=val in MATERIAL[obj]['hues']
                    if hit is not None:hit=bool(hit and e)
                    if reuse:assert hit==oldcases[key]['hit'] and raw==oldcases[key]['output'] and e==oldcases[key]['eos']
                    by[key]=dict(case_id=key,obj=obj,mode=m,frame=q['frame'],value=q['value'],source=q['reuse'],output=raw,normalized=val,hit=hit,eos=e,generated_ids=seq,row=i,file=fn)
    assert count==66*4*5120 and len(by)==66
    write_lines(w/'case_results.jsonl',[by[q['case_id']] for q in qs])
    identity=all(by[k+'/id/'+m]['hit'] for k in CELLS for m in ('name','formula'))
    calib=all(by['blank/'+m]['hit'] for m in ('name','formula'))
    known=set('black gray white red pink yellow green blue orange purple brown colorless violet silver gold'.split())|{h for m in MATERIAL.values() for h in m['hues']}
    known|={'blue-green','colorless or white','white or colorless'}
    panels=[]
    ref_tables={};ceiling={};loo={}
    for axis in (0,1):
        buckets={}
        for k,ions in CELLS.items():buckets.setdefault(ions[axis],[]).append(k)
        cap=0
        for ion,ks in buckets.items():
            hits=Counter(h for k in ks for h in references(k))
            cap+=max(hits.values())
            ref_tables[ion]=dict(objects=ks,options={k:sorted(references(k)) for k in ks},best=max(hits.values()),winners=[h for h in hits if hits[h]==max(hits.values())])
            for k in ks:
                votes=Counter()
                for other in ks:
                    if other!=k:
                        for h in references(other):votes[h]+=1/len(references(other))
                loo[ion+'/'+k]=sum(votes[h] for h in references(k))/sum(votes.values())
        ceiling[axis]=cap
    for f in (0,1):
        grid=[];base=[0,0];ok=[True,True]
        for k,ions in CELLS.items():
            full=[by[f'{k}/{m}/{f}'] for m in ('name','formula')]; controls=[by[f'ion/{ion}/{f}'] for ion in ions]
            valid=[r['eos'] and r['normalized'] in known for r in controls]
            scores=[bool(v and r['normalized'] in MATERIAL[k]['hues']) for r,v in zip(controls,valid)]
            for a in (0,1):base[a]+=2*int(scores[a]);ok[a]&=valid[a]
            grid.append(dict(k=k,full=[r['output'] for r in full],hits=sum(r['hit'] for r in full),single=[r['output'] for r in controls],valid=valid,single_matches=scores))
        correct=sum(r['hits'] for r in grid);measured=[v if valid else None for v,valid in zip(base,ok)]
        panels.append(dict(frame=f,named=correct,grid=grid,component=measured,pass_frame=identity and calib and correct==8 and all(ok) and correct>max(base) and correct>2*max(ceiling.values())))
    oxide_names=all(by[k+'/id/'+m]['hit'] for k in ('cuo','mgo') for m in ('name','formula'))
    oxide_frames=[];cation_pairs={}
    for panel in panels:
        rows=[r for r in panel['grid'] if r['k'] in ('cuo','mgo')]
        named=sum(r['hits'] for r in rows);valid=all(r['valid'][1] for r in rows)
        shared=2*sum(r['single_matches'][1] for r in rows) if valid else None
        oxide_frames.append(dict(named=named,oxide=shared,passed=oxide_names and calib and named==4 and valid and named>shared))
    for c in ('Cu','Mg'):
        keys=[k for k,ions in CELLS.items() if ions[0]==c]
        cation_pairs[c]=sum(all(by[f'{k}/{m}/{f}']['hit'] for k in keys) for m in ('name','formula') for f in (0,1))
    audit=annotate(w)
    save(w/'conclusion.json',dict(questions=len(qs),new=22,reused=44,ended=sum(r['eos'] for r in by.values()),new_ended=sum(r['eos'] for r in by.values() if not r['source']),
        identity=identity,calibration=calib,panels=panels,oracle=ceiling,baseline_reference=ref_tables,leave_one_out=loo,old_audit=audit,independent_reviewers=0,
        gate=all(p['pass_frame'] for p in panels),oxide_frames=oxide_frames,oxide_identified=oxide_names,matched_metal=cation_pairs,independent_rectangles=1,interventions=0))
    save(w/'validation.json',dict(checked_token_and_argmax=66,checked_old_raw=44,B20_values=count))
    roles={n:'native_field' for n in read(w/'native.json')['files']}
    roles.update(dict.fromkeys(['material.json','panel.jsonl','native-answers.jsonl','validation.json','description-key.jsonl','description-blind.jsonl'],'evidence'))
    roles.update(dict.fromkeys(['native.json','registration.json','preflight.json','history.json'],'reproducibility'))
    for rel in read(w/'protocol.json')['analysis']['selection']['deps']:
        src=ROOT/rel;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))
    print('Scored',[(p['named'],p['component'],p['pass_frame']) for p in panels],flush=True)

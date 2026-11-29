from pathlib import Path
import shutil
import unicodedata
import numpy as np
from unaided_grape_seed import ROOT,PARENT,MODEL,COLORS,DISCOVERY,RESERVE,SITES,read,save,lines,write_lines,file_sha

def normal(s):
    return unicodedata.normalize('NFC',s).strip().casefold().removesuffix('.')

def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(w/'questions.jsonl');native=read(w/'native.json');ans={a['case_id']:a for a in lines(w/'native-answers.jsonl')}
    fp=lambda bits:(bits.astype(np.uint32)<<16).view(np.float32)
    seen=set();ncoords=0
    for n,h in native['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as d:
            v=(fp(d['before20'])+fp(d['write20'])).view(np.uint32)
            assert np.array_equal(((v+0x7fff+((v>>16)&1))>>16).astype(np.uint16),d['after20']);ncoords+=v.size
            for j,cid in enumerate(d['ids'].tolist()):
                x=fp(d['logits'][j]);assert np.isfinite(x).all() and x.argmax()==ans[cid]['generated_ids'][0] and cid not in seen;seen.add(cid)
    assert seen==set(ans) and ncoords==len(qs)*4*5120 and native['positions']==SITES
    rows=[]
    for q in qs:
        a=ans[q['case_id']];raw=a['output'];ids=a['generated_ids'];end=a['eos'];task=q['task']
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        assert tok.decode(ids[:-1] if end else ids,skip_special_tokens=False)==raw and end==(ids[-1] in native['eos'])
        key=normal(raw)
        if task=='alias':
            for suf in (' grapes',' grape'):
                if key.endswith(suf):key=key[:-len(suf)];break
        target=q['target'];m=DISCOVERY.get(q['obj'],{})
        hit=end and (key in [normal(v) for v in q['accepted']] if task in ('crop','alias') else raw==target)
        rows.append({k:q[k] for k in ('case_id','obj','name','frame','task','target')}|a|dict(correct=bool(hit) if target else None,
            registered_correct=(end and raw==m['registered']) if m.get('registered') and task in ('bare','class') else None,
            shade=end and task in ('bare','class') and key in m.get('additional_shades',[]),counterexample='未中冻结答案或格式' if target and not hit else None))
    by={r['case_id']:r for r in rows};old={r['case_id']:r for r in lines(PARENT/'case_results.jsonl')}
    assert all(native[k]==read(PARENT/'native.json')[k] for k in ('weights','width','start'))
    old_ids=['generic/skin/0','generic/skin/1','blank/alias']+[f'{k}/skin/{f}' for k in ('thompson','sultanina') for f in (0,1)]+[f'{k}/{t}' for k in ('thompson','sultanina') for t in ('crop','alias')]
    oldq={q['case_id']:q for q in lines(PARENT/'questions.jsonl')}
    for cid in old_ids:
        a=old[cid];q=oldq[cid];assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        assert a['eos'] and tok.decode(a['generated_ids'][:-1],skip_special_tokens=False)==a['output']
    write_lines(w/'reused-cases.jsonl',[dict(source=q,answer=old[q['case_id']]) for q in (oldq[c] for c in old_ids)])
    comp=[];gates={}
    def basic(a):return a['output'] if a['eos'] and a['output'] in COLORS else None
    for cv,meta in {**DISCOVERY,'anchor':dict(names=['Thompson Seedless','Sultanina'],seed='seedless',target='green')}.items():
        cells=[];recognize=[];aliases=[]
        for i,name in enumerate(meta['names']):
            key=f'{cv}/{i}';oldkey=('thompson','sultanina')[i];anchor=cv=='anchor'
            cr,al=(old[oldkey+'/crop'],old[oldkey+'/alias']) if anchor else (by[key+'/crop'],by[key+'/alias'])
            recognize.append(cr['correct']);aliases.append(al['correct'])
            for f in (0,1):
                seed=meta['seed'];hue=meta['target'];bare=old[f'{oldkey}/skin/{f}'] if anchor else by[f'{key}/bare/{f}']
                named=by[f'anchor/{oldkey}/class/{f}' if anchor else f'{key}/class/{f}']
                compare={'bare':bare,'named_class':named,'generic':old[f'generic/skin/{f}'],'seed_only':by[f'baseline/seed/{seed}/{f}'],
                         'table_only':by[f'baseline/table/{f}'],'matched_class':by[f'baseline/class/{seed}/{f}']}
                answers={k:basic(v) for k,v in compare.items()};good={k:int(v==hue) for k,v in answers.items()}
                cell=dict(obj=cv,name=name,frame=f,target=hue,answers=answers,case_ids={k:v['case_id'] for k,v in compare.items()},
                    gain_generic=good['bare']-good['generic'],gain_seed=good['bare']-good['seed_only'],gain_matched=good['named_class']-good['matched_class'],
                    matched_changed=answers['named_class']!=answers['matched_class'])
                cells.append(cell);comp.append(cell)
        flags=dict(crops=all(recognize),aliases=all(aliases),blank=old['blank/alias']['correct'],both_bare=all(c['answers']['bare']==meta['target'] for c in cells),
            generic_opportunities=all(c['answers']['generic'] is not None and c['answers']['generic']!=meta['target'] for c in cells),
            seed_opportunities=all(c['answers']['seed_only'] is not None and c['answers']['seed_only']!=meta['target'] for c in cells),
            matched_opportunities=all(c['answers']['matched_class'] is not None and c['answers']['matched_class']!=meta['target'] for c in cells),
            both_class=all(c['answers']['named_class']==meta['target'] for c in cells))
        gains=[c['gain_matched'] for c in cells]
        gates[cv]=dict(passed=all(flags.values()),conditions=flags,crop_hits=sum(recognize),alias_hits=sum(aliases),hits_bare=sum(c['answers']['bare']==meta['target'] for c in cells),
            hits_named=sum(c['answers']['named_class']==meta['target'] for c in cells),hits_control=sum(c['answers']['matched_class']==meta['target'] for c in cells),
            wins=gains.count(1),losses=gains.count(-1),ties=gains.count(0))
    release=all(any(gates[k]['passed'] for k,m in DISCOVERY.items() if m['seed']==seed) for seed in ('seedless','seeded'))
    write_lines(w/'comparisons.jsonl',comp);write_lines(w/'case_results.jsonl',rows)
    save(w/'validation.json',dict(input_retokenized=len(qs),old_inputs=len(old_ids),argmax=len(seen),B20_values=ncoords,native=native['weights']))
    save(w/'conclusion.json',dict(run=read(w/'registration.json')['id'],new=len(qs),ended=sum(a['eos'] for a in rows),reused=len(old_ids),cultivars=gates,
        held_release=release,reserved=list(RESERVE),held_measured=0,new_cultivars=len(DISCOVERY),interventions=0))
    roles={n:'native_field' for n in native['files']};roles.update(dict.fromkeys(['material.json','comparisons.jsonl','reused-cases.jsonl','native-answers.jsonl','validation.json'],'evidence'))
    roles.update(dict.fromkeys(['native.json','registration.json','preflight.json','history.json'],'reproducibility'))
    for rel in read(w/'protocol.json')['analysis']['selection']['deps']:
        src=ROOT/rel;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))
    print('Discovery complete.',len(qs),'new;',len(old_ids),'reused; release reserved panel:',release,flush=True)

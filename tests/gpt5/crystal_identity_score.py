"""Score the complete response and verify native first-token and residual tensors."""
import re
import shutil
import unicodedata
import numpy as np
from crystal_identity import ROOT,MODEL,ITEMS,GROUPS,PAIRS,SITES,COLORS,work,read,save,lines,write_lines,file_sha
from unaided_pear_score import fp

def plain(s):
    return unicodedata.normalize('NFKC',s).strip().removesuffix('.').strip()

def color(s):
    s=plain(s).casefold().replace('colourless','colorless').replace('grey','gray')
    s=re.sub(r'^(?:very |pale |light |dark |deep |bright |brilliant |intense )+', '', s)
    return re.sub(r'(blue|green|bluish|greenish|orange|red)[ -](green|blue|red|orange)$',r'\1-\2',s)

def formula(s):
    s=plain(s).strip('$').replace('\\(','').replace('\\)','')
    for macro in ('\\mathrm','\\text','\\ce'):s=s.replace(macro,'')
    return re.sub(r'\s+','',s.replace('\\cdot','·').replace('⋅','·').replace('*','·').replace('.','·').replace('_','').replace('{','').replace('}',''))

def name(s):
    return re.sub(r'\s*\(\s*([iv]+)\s*\)\s*',r'(\1) ',plain(s).casefold().replace('sulph','sulf')).strip()

def score(w,stage):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(w/'panel.jsonl');out={};ncoords=0
    for reuse in (False,True):
        relevant={(q['reuse'] or q['case_id']):q for q in qs if bool(q['reuse'])==reuse}
        if not relevant:continue
        folder=work('discovery') if reuse else w;native=read(folder/'native.json');assert native['positions']==SITES
        answers={r['case_id']:r for r in lines(folder/'native-answers.jsonl')}
        source={r['case_id']:r for r in lines(folder/'questions.jsonl')}
        for n,h in native['files'].items():
            assert file_sha(folder/n)==h
            with np.load(folder/n,allow_pickle=False) as a:
                for j,key in enumerate(a['ids'].tolist()):
                    if key not in relevant:continue
                    q=relevant[key];raw=answers[key];s=raw['output'];end=raw['eos'];seq=raw['generated_ids'];cid=q['case_id']
                    assert q['sites']==source[key]['sites'] and tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']==source[key]['input_ids']
                    logits=fp(a['logits'][j]);assert np.isfinite(logits).all() and int(logits.argmax())==seq[0]
                    assert tok.decode(seq[:-1] if end else seq,skip_special_tokens=False)==s and end==(seq[-1] in native['eos'])
                    v=(fp(a['before20'][j])+fp(a['write20'][j])).view(np.uint32)
                    assert np.array_equal(((v+0x7fff+((v>>16)&1))>>16).astype(np.uint16),a['after20'][j]);ncoords+=v.size
                    m=ITEMS.get(q['obj']);mode=q['mode']
                    if q['obj']=='blank':a0=plain(s).casefold();ok=a0=='unknown';strict=s=='unknown'
                    elif mode=='id-name':a0=formula(s);ok=a0==formula(m['formula']);strict=s==m['formula']
                    elif mode=='id-formula':a0=name(s);ok=a0 in [name(x) for x in [m['name'],*m['aliases']]];strict=s==m['name']
                    else:a0=color(s);ok=a0 in m['hues'] if m else None;strict=s in m['hues'] if m else None
                    assert cid not in out
                    out[cid]=dict(case_id=cid,obj=q['obj'],mode=mode,frame=q['frame'],value=q['value'],source=q['reuse'],output=s,eos=end,generated_ids=seq,normalized=a0,
                        hit=bool(ok and end) if ok is not None else None,strict=bool(strict and end) if strict is not None else None,file=n,row=j)
    assert len(qs)==len(out) and ncoords==len(qs)*4*5120
    fs=(0,1) if stage=='discovery' else (0,2)
    calib=all(out['blank/'+m]['hit'] for m in ('name','formula'))
    comparisons=[]
    known=set(COLORS)|{'colorless','violet','silver','gold'}|set(x for m in ITEMS.values() for x in m['hues'])
    for k,t in PAIRS[stage]:
        pair=[k,t];assert set(ITEMS[k]['hues']).isdisjoint(ITEMS[t]['hues']);family=ITEMS[k]['family'];assert ITEMS[t]['family']==family
        okid=all(out[f'{obj}/id/{m}']['hit'] for obj in pair for m in ('name','formula'))
        stats=[]
        for f in fs:
            fam,gen=[out[f'control/{cl}/{f}'] for cl in (family,'salt')]
            actual=[out[f'{obj}/{mode}/{f}'] for obj in pair for mode in ('name','formula')]
            counts=[sum(r['eos'] and r['normalized'] in ITEMS[z]['hues'] for z in pair for _ in (0,1)) for r in (fam,gen)]
            valid=all(r['eos'] and r['normalized'] in known for r in (fam,gen))
            named=sum(r['hit'] for r in actual)
            stats.append(dict(frame=f,named=named,family_hits=counts[0],generic_hits=counts[1],family_raw=fam['output'],generic_raw=gen['output'],
                baseline_valid=valid,pass_frame=valid and named==4 and named>max(counts)))
        comparisons.append(dict(members=pair,identity=okid,frames=stats,passed=calib and okid and all(x['pass_frame'] for x in stats)))
    rows=[out[q['case_id']] for q in qs]
    write_lines(w/'case_results.jsonl',rows)
    save(w/'validation.json',dict(tokenizer_inputs=len(qs),argmax=len(qs),raw_output_and_eos=len(qs),B20_values=ncoords))
    save(w/'conclusion.json',dict(stage=stage,new=sum(not r['source'] for r in rows),all=len(rows),ended=sum(r['eos'] for r in rows),calibration=calib,
        compounds=len(GROUPS[stage]),identities=[sum(r['hit'] for r in rows if r['obj'] in ITEMS and r['mode']==m) for m in ('id-name','id-formula')],
        color_hits=sum(r['hit'] for r in rows if r['mode'] in ('name','formula')),pairs=comparisons,gate=all(z['passed'] for z in comparisons),interventions=0))
    roles={n:'native_field' for n in read(w/'native.json')['files']}
    roles.update(dict.fromkeys(['material.json','panel.jsonl','native-answers.jsonl','validation.json'],'evidence'))
    roles.update(dict.fromkeys(['native.json','registration.json','preflight.json','history.json'],'reproducibility'))
    for rel in read(w/'protocol.json')['analysis']['selection']['deps']:
        s=ROOT/rel;shutil.copyfile(s,w/s.name);roles[s.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))
    print(stage,read(w/'conclusion.json'),flush=True)

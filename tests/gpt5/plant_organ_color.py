"""A typed, provenance-preserving flower/fruit colour panel from six open AusTraits sources."""
from collections import Counter, defaultdict
import csv
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import object_color_form_transfer as F
from object_color_source_view import build
from real_object_color_material import COLORS,write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from long_color_binding import checked_model_snapshot

S=F.S;B=F.B;ENTRY=ROOT/'tests/gpt5/plant_organ_color.py';OUT=S.OUT.parent/'plant_part_color_material_v1'
REV='d908635da2ac6b7013c0e4f5b0fc1b608ff33b3e'
STUDIES=['SPRAT_2025_2','NHNSW_2014_2','NHNSW_2023','NHNSW_2024','RBGV_2023','eFLOWER_Dun_2022']
RULES=dict(unit='Exact species binomial, no fuzzy synonym joining. Six specified input datasets; retain every source colour assertion including ambiguity, excluded rows, descriptions and source identifiers. Use exactly one of the eleven common English colour labels (grey=gray) and reject multicolour, unscored values or disagreement for that organ. Exclude an ineligible organ even if some other records label it confidently. This is a conservative subset of botanical descriptions, not a count of specimens. Sources can overlap and are not independent votes.',
    split='Test species with different unambiguous flower and fruit reference colours. Pick one species per genus and order genera by fixed SHA256 salt; cap 128 genera; allocate alternately to pilot/held. Unknown training-data familiarity and Latin epithets can provide hints. All 4 rendered questions (same species, two organs, two frames) stay together, only the English organ word changes within each pair.',
    behavior='Strict entire lowercase colour value followed by EOS, no punctuation/whitespace and no constrained decoding. Gray/grey equivalent. Each frame x organ must score >=75% and the two organs of each species must jointly match on >=60% in both frames separately. Each stage has >=12 genera. Pilot failure keeps entire holdout unopened. Report lowercase formatting, exact first token and wrong colours. Compare model pair hits against per-organ and overall modal predictors, one vote per genus, leave-one-genus-out for pilot and freeze pilot-only predictions for held. Ties settled lexicographically. No post-hoc substitutions.',
    native='Measure full last-prompt B39 G/U/A, postattention and final residual as observational provenance. These prompts test discrimination of two real organ-specific colours, not colour circuitry or reflectance. No causal intervention registered in this phase; retain failures and abstentions as they occur.')

def versions():return F.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}

def field(r,study):
    if study=='eFLOWER_Dun_2022':
        if r['Character']!='150. Floral colour (D1)':return
        v=r['trait_value'];match=re.fullmatch(r'150\. Floral colour \(D1\): \([A-Za-z0-9]+\) (.+)',v)
        return r['Taxon'],'flower',v,match[1] if match else v,r['FullRef'] or r['Reference'],('author marked duplicate' if r['omit_duplicate'] not in ('','NA') else None)
    trait=r.get('plant_trait',r.get('trait_name'))
    if trait not in ('flower_colour','fruit_colour'):return
    taxon=r['original_name'] if study=='NHNSW_2014_2' else r['taxon_name']
    val=r.get('trait_value',r.get('value'))
    origin=r.get('reference') or r.get('Source') or r.get('created_by') or ''
    skip='inferred label' if 'inferred' in (origin+' '+str(r.get('flora_value',''))).lower() else None
    return taxon,trait.split('_')[0],val,val,origin,skip

def material():
    root=OUT/'upstream';sources={};obs=[];values=defaultdict(lambda: defaultdict(set));ids=defaultdict(list)
    for name in STUDIES:
        p=root/'data'/name/'data.csv';meta=p.with_name('metadata.yml')
        sources[name]=dict(data_sha=file_sha(p),metadata_sha=file_sha(meta),url=f'https://github.com/traitecoevo/austraits.build/tree/{REV}/data/{name}')
        with p.open(encoding='utf-8-sig',newline='') as f:
            for i,r in enumerate(csv.DictReader(f),2):
                record=field(r,name)
                if record is None:continue
                taxon,organ,raw,val,ref,skip=record;v=val.strip().casefold();v='gray' if v=='grey' else v
                if not re.fullmatch(r'[A-Z][a-z]+ [a-z][a-z-]+',taxon):skip=skip or 'outside exact binomial rule'
                case=f'{name}/{i}';obs.append(dict(row_id=case,taxon=taxon,organ=organ,raw=raw,label=v,source=ref,skip=skip))
                if skip:continue
                values[taxon][organ].add(v);ids[taxon,organ].append(case)
    write_lines(OUT/'organ-observations.jsonl',obs);pairs=[]
    for taxon,v in sorted(values.items()):
        if set(v)!={'flower','fruit'}:continue
        precise=all(len(a)==1 and a<=set(COLORS) for a in v.values())
        pairs.append(dict(taxon=taxon,genus=taxon.split()[0],colors={k:sorted(a) for k,a in v.items()},precise=precise,
            differs=precise and v['flower']!=v['fruit'],rows={k:ids[taxon,k] for k in v}))
    write_lines(OUT/'paired-material.jsonl',pairs)
    priority=lambda x:hashlib.sha256(('AI2050-plant-organ-v1|'+x).encode()).hexdigest()
    genera=defaultdict(list)
    for q in pairs:
        if q['differs']:genera[q['genus']].append(q)
    chosen=[]
    for i,g in enumerate(sorted(genera,key=priority)[:128]):
        chosen.append(min(genera[g],key=lambda q:priority(q['taxon']))|dict(cohort='held' if i%2 else 'discovery'))
    save(OUT/'source-inventory.json',dict(commit=REV,sources=sources,raw_rows=len(obs),binomials=len(values),both_organs=len(pairs),
         unambiguous_pairs=sum(q['precise'] for q in pairs),different_pairs=sum(q['differs'] for q in pairs),eligible_genera=len(genera),selected=len(chosen),
         license='CC BY 4.0, credit AusTraits, source authors in each metadata.yml, National Herbarium of NSW and PLantNET',definition=RULES['unit']))
    return chosen

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='真实同物种花果颜色研究冻结')
    hist=B.read(OUT/'center-history.json');assert hist['queries'][0]['total']==0
    panel=material();assert len(panel)>=24, 'Insufficient independent genera'
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);qs=[]
    for q in panel:
        for frame,start in enumerate(['A botanical reference is being indexed by scientific name. The name identifies an actual plant species. Consider its ordinary appearance, without paint or artificial lighting.',
                                      'A field botanist is preparing a catalogue of visible plant traits. Each record names a real species and a single organ. The entry should describe that organ in its usual developed state.']):
            for organ in ('flower','fruit'):
                name=q['taxon'];expected=q['colors'][organ][0]
                prompt=f"{start}\nScientific name: {name}.\nOrgan: {organ}.\nWhat is the typical visible color of this organ?\n"+F.FORMAT
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False);ids=tok.encode(chat,add_special_tokens=False)
                assert len(ids)+S.CAP<=S.WIDTH
                qs.append(dict(case_id=f"{q['cohort']}-{name}-{organ}-{frame}",family_id=q['genus'],cohort=q['cohort'],noun=name,genus=q['genus'],part=organ,
                    color=expected,expected=expected,position='last prompt token',source='flora',card=None,frame=frame,prompt=prompt,
                    actual_input=chat,input_ids=ids,source_row_ids=q['rows'][organ]))
    qp=OUT/'questions.jsonl';write_lines(qp,qs);sha=file_sha(qp);prev=B.read(F.OUT/'plan.json');v=versions();sel=prev['analysis']['selection']
    s=RULES|dict(choices=sel['choices'],view_units=sel['candidates']['units']+[16269],versions=v,inventory_sha=file_sha(OUT/'source-inventory.json'),
        obs_sha=file_sha(OUT/'organ-observations.jsonl'),pairs_sha=file_sha(OUT/'paired-material.jsonl'),history_sha=file_sha(OUT/'center-history.json'))
    p=prev|dict(title='真实植物按部位选色：同一物种花和果实的无提示自由命名与整属留出',
        objective='固定物种与问题，仅更换花和果实，模型能否给出两个不同且分别符合有出处参照的颜色？',
        principle=RULES['unit'],criteria=RULES['behavior'],hypothesis='物种身份与器官共同支持对两个典型色的严格命名。',alternatives='只给出常见花色与果色，或物种罕见、参考分歧、颜色知识不足。',
        family_ids=['real-object-color','plant-organ-color','typical-color-naming'],
        dataset=prev['dataset']|dict(id='austraits-flower-fruit-binomial',revision='1',case_count=len(qs),questions_file_sha256=sha,content_sha256=sha,
            split_manifest_sha256=digest([(q['genus'],q['cohort']) for q in qs]),exposure=RULES['split']),
        acquisition=prev['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=file_sha(ENTRY),code_sha256=digest(v),environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[39],targets=['B39/U'+str(i) for i in s['view_units']],readouts=['last prompt token'],boundary=RULES['native'])),
        analysis=dict(method_version='real-plant-organ-colour.v1',selection=s,code_sha256=digest(v),scoring_sha256=digest(s),required_artifact_roles=['questions','results','case_results','native_field']),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(p);save(OUT/'plan.json',p);print(len(qs),B.read(OUT/'source-inventory.json')['eligible_genera'],digest(p),flush=True)

def score(rows,pilot,tokenizer):
    cells={};pairs={};baselines={}
    for r in rows:
        r['correct']=r['eos'] and r['output'] in ([r['expected'],'grey'] if r['expected']=='gray' else [r['expected']])
        r['form_ok']=bool(r['eos'] and re.fullmatch('[a-z]+',r['output']))
        first=tokenizer.decode([r['first_token_id']],skip_special_tokens=False)
        r['first_exact']=first in ([r['expected'],'grey'] if r['expected']=='gray' else [r['expected']])
        r['counterexample']=None if r['correct'] else 'Generated value differs from organ reference or exact format'
    for f in (0,1):
        rr=[r for r in rows if r['frame']==f];byname=defaultdict(dict)
        for r in rr:byname[r['noun']][r['part']]=r
        for part in ('flower','fruit'):
            data=[z[part] for z in byname.values()];hits=sum(r['correct'] for r in data)
            cells[f'{f}/{part}']=dict(n=len(data),hits=hits,form=sum(r['form_ok'] for r in data),first_exact=sum(r['first_exact'] for r in data),passed=len(data)>=12 and hits>=.75*len(data))
        hit=sum(all(v[part]['correct'] for part in ('flower','fruit')) for v in byname.values());pairs[str(f)]=dict(n=len(byname),both=hit,passed=len(byname)>=12 and hit>=.60*len(byname))
        priors=Counter()
        for n,v in byname.items():
            gen=v['flower']['family_id'];t=[r for r in pilot if r['frame']==0 and r['family_id']!=gen]
            def mode(arr):
                counts=Counter(x['expected'] for x in arr);return min(counts,key=lambda k:(-counts[k],k))
            for kind in ('global','organ'):
                predicted={part:mode(t if kind=='global' else [r for r in t if r['part']==part]) for part in ('flower','fruit')}
                priors[kind+'-both']+=all(predicted[k]==v[k]['expected'] for k in predicted)
                for k in predicted:priors[kind+'-'+k]+=predicted[k]==v[k]['expected']
        baselines[str(f)]=priors
    return dict(passed=all(v['passed'] for v in [*pairs.values(),*cells.values()]),cells=cells,pairs=pairs,baselines=baselines)

def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=B.rows(qp);p=B.read(qp.parent/'protocol.json');s=p['analysis']['selection'];rid=B.read(qp.parent/'review.json')['server_run_id']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='同物种双器官原生测量')
    assert rid and s['versions']==versions() and file_sha(qp)==p['dataset']['content_sha256'] and digest(p)==B.read(qp.parent/'preflight.json')['plan_sha256']
    checked_model_snapshot();arts={'sources.zip':'script','plant-reference.zip':'evidence'};records=[];report=dict(run_id=rid,state='started',gates={})
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
    with ZipFile(w/'plant-reference.zip','w',ZIP_DEFLATED) as z:
        for n in ['center-history.json','source-inventory.json','organ-observations.jsonl','paired-material.jsonl']:z.write(OUT/n,n)
        z.write(OUT/'upstream/LICENCE','LICENCE')
        inventory=B.read(OUT/'source-inventory.json')
        for study in STUDIES:
            for n,fieldname in [('data.csv','data_sha'),('metadata.yml','metadata_sha')]:
                path=OUT/'upstream/data'/study/n
                assert file_sha(path)==inventory['sources'][study][fieldname]
                z.write(path,'data/'+study+'/'+n)
    def flush():
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
        write_lines(w/'case_results.jsonl',records);save(w/'conclusion.json',report)
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine()
        try:
            for stage in ('discovery','held'):
                q=[r for r in qs if r['cohort']==stage];chunks,rr,n=S.strict_generate(m,q,s,w);del chunks
                if stage=='discovery':pilot=rr
                g=score(rr,pilot,m.tok);report['gates'][stage]=g;records+=rr;arts[n]='native_field';flush()
                if not g['passed']:break
        finally:m.close()
    known={r['case_id'] for r in records};fail=next((k for k,v in report['gates'].items() if not v['passed']),None)
    for q in qs:
        if q['case_id'] not in known:
            records.append({k:q[k] for k in ('case_id','family_id','noun','part','cohort','expected','frame')}|dict(input=q['prompt'],missing='Pilot gate failed, held-out genus not run'))
    for r in records:r.update(run_id=rid,missing_intervention='Natural behavioural study only')
    report.update(state='completed',measured=len(known),prepared=len(qs),strict=sum(r.get('correct',False) for r in records),eos=sum(r.get('eos',False) for r in records),
        missing=len(qs)-len(known),stopped_at=fail,inventory=B.read(OUT/'source-inventory.json'))
    build(w,records,qs,s['view_units'])
    page=w/'object-source-3d.html';html=page.read_text(encoding='utf-8')
    page.write_text(html.replace('<h1>物体常识色与档案色</h1>','<h1>同一物种的花色与果色</h1>').replace('<title>真实物体与档案色 · B39</title>','<title>花色与果色 · B39</title>'),encoding='utf-8')
    arts['object-source-3d.html']='derived';flush()

if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()

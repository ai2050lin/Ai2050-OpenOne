"""Unprompted powder colours with a matched one-token crystal-water count."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request
from unittest.mock import patch
import json
import os
import re
import shutil
import sys

from solid_form_test import ROOT, MODEL, Client, checked_dir, read, save, lines, write_lines, digest, file_sha, parent
import solid_form_test as previous

OUT=previous.OUT.parent/'hydration_powder_v1'
ENTRY=Path(__file__).resolve()
METHOD='unaided-fixed-powder-hydration-count.v1'
TITLE='同一种盐的粉末能否随结晶水数准确换色或保色'
WHY='固定观察形态、金属与阴离子，只替换结晶水数；以两种同水数粉末配对，比对只给物名与只给结晶水数，预测新盐和新句式。'
TF='https://assets.thermofisher.com/chem-specs-pdf/retrievePdf?'
REF={
 'copper':('硫酸铜','copper(II) sulfate','CuSO4','5',('white','light gray','grayish white'),('blue',),
    [TF+'rootSku=033308&sku=033308.A3','https://labchem-wako.fujifilm.com/us/product/spec_03-0444.pdf?jeAttribute=E','https://labchem-wako.fujifilm.com/europe/product/spec_03-0441.pdf?jeAttribute=E']),
 'sodium':('硫代硫酸钠','sodium thiosulfate','Na2S2O3','5',('white',),('white',),
    [TF+'rootSku=A17629&sku=A17629.36','https://www.mpbio.com/media/document/infor/S/6/6/5/0/S6650.pdf']),
 'cobalt':('氯化钴','cobalt(II) chloride','CoCl2','6',('blue',),('pink','red','red-purple','purple'),
    ['https://www.thermofisher.com/order/catalog/product/B22031.36','https://caissonlabs.com/wp-content/uploads/CN-C007-SDS-REV00.pdf',TF+'rootSku=A16346&sku=A16346.30']),
 'magnesium':('氯化镁','magnesium chloride','MgCl2','6',('white',),('white',),
    [TF+'rootSku=012315&sku=012315.A7',TF+'rootSku=012288&sku=012288.A9'])}
GROUPS={'discovery':('copper','sodium'),'transfer':('cobalt','magnesium')}
FRAMES={'discovery':(0,1),'transfer':(0,2)}
QUESTIONS=[
 'The sample is a pure crystalline powder in a sealed vial at room temperature. Its hydration state is unchanged. Under neutral daylight, what color does the bulk powder typically appear? Reply with a short English color description.',
 'A catalog describes the visible appearance of a pure powdered specimen kept sealed at room temperature with its original composition. Under ordinary daylight, what color would an observer record for this powder? Give only a short English color description.',
 'A sealed specimen has retained the composition stated on its label. It is a pure powder at room temperature. What color is the bulk material expected to show in daylight? Respond with only the short English color description.']
SITES=['salt identifier end','water count end','question end','final input token']
RULE=dict(design=WHY,split='Discovery: independent salts of copper and sodium, both five waters, frames 1 and 2. Transfer: two salts sharing chloride but different cations, both six waters, frames 1 and 3; separate forward after technical validation of discovery. Two representations are repeated observations of each salt. No new candidate selection between stages. Compare both predicted changes and retentions irrespective of direction of discovery.',
 gate='For each salt require both endpoints correct in both identifiers and both frames. Each switch is two distinct unique colours, and retention is a shared admissible colour. For each frame require named accuracy to strictly exceed each empirical control and best fixed salt-only and count-only answer; a missing or ambiguous baseline is unassessable. Both panels required, with independent salt and frame transfer; original 24 independent identity pairs also required for intervention. A conservative sensitivity score charges all missing empirical baselines as correct, reported separately.',
 score='Complete natural English colour answer. Enumerated colour synonyms, compound and shade rules fixed in hydration_score.py before collection. Score only all parsed hues compatible with the applicable powder specifications. Do not infer powder colour from solution or single crystal. Report raw words, missing, multicolour and exact switches individually.',
 limits='Four directed reagent identities, hydration locked in text, sealed ideal specimen. Common compositions may already be familiar. Printed digit can retrieve a memorised phrase. Catalogue appearance ranges and individual batch are distinct. No direct substitution of causal or storage claims. Complete interventions 0.')
def work():return Path(read(OUT/'work.json')['work'])

def history(token):
    checked_dir(OUT,3*2**30,operation='检索粉末结晶水共同参照')
    c=Client(token_file=token);found=[];parents={};counts={}
    for field,term in [('method',METHOD),*(('q',v) for v in ('结晶水','水合物','无水','粉末','硫酸铜','硫代硫酸钠','氯化钴','氯化镁','晶体身份'))]:
        result=c.request('/runs?'+urlencode({field:term,'limit':50}))
        found.append(dict(term=term,total=result['total'],items=[(x['id'],x['plan']['title']) for x in result['items']]))
    for d in (*previous.PARENTS,previous.work()):
        ack=read(d/'closeout.json');r=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert r['receipt_sha256']==ack['receipt'] and r['readback_verified'] and not r['missing_core_roles']
        hashes={a['name']:a['sha256'] for a in r['artifacts']}
        names=('questions.jsonl','case_results.jsonl','protocol.json','native.json')
        assert all(hashes[n]==file_sha(d/n) for n in names)
        parents[ack['run']]=dict(work=ack['work'],receipt=ack['receipt'],hashes={n:hashes[n] for n in names})
    snapshot=read(previous.work()/'protocol.json')['acquisition']['model_snapshot']
    for term in [x[1] for x in REF.values()]:
        url=c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=term,source='case',snapshot=snapshot,limit=1,offset=1000000000))
        with c.http.open(Request(url,headers={**c.auth,'Accept':'application/json'}),timeout=35) as stream:r=json.load(stream)
        assert not r['items'] and r['visibility']=='authorized'
        counts[term]=dict(total=r['total'],omissions=r['omissions'])
    save(OUT/'history.json',dict(queries=found,parents=parents,case_counts=counts,increment=WHY))
    print([(q['term'],q['total']) for q in found],counts,flush=True)

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='冻结结晶水形态和行为门')
    hist=read(OUT/'history.json');assert hist['queries'][0]['total']==0
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    old={tuple(q['input_ids']) for v in hist['parents'].values() for q in lines(ROOT/v['work']/'questions.jsonl')}
    rows={};pairs={}
    def add(k,mode,f,n,stage):
        key=f'{k}/{mode}/{f}/{n}'
        if key in rows:return rows[key]
        value=REF[k][1 if mode=='name' else 2] if k in REF else 'unspecified'
        prefix='Salt identifier: '+value+'.\nWater molecules per salt formula unit: '
        prompt=prefix+n+'\n'+QUESTIONS[f]
        assert not re.search(r'\b(white|black|blue|red|gray|grey|pink|green|purple|orange|yellow|colorless)\b',prompt,re.I)
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        e=tok(chat,add_special_tokens=False,return_offsets_mapping=True);start=chat.index(prompt)
        def site(at):return next(i for i,(l,r) in enumerate(e.offset_mapping) if l<=at<r)
        sites=[site(start+len('Salt identifier: ')+len(value)-1),site(start+len(prefix)+len(n)-1),site(chat.index('?',start+len(prefix)+len(n))),len(e.input_ids)-1]
        assert sites==sorted(sites) and len(e.input_ids)+20<=128 and tuple(e.input_ids) not in old
        rows[key]=dict(case_id=key,obj=k,family_id=k,mode=mode,frame=f,count=n,stage=stage,value=value,prompt=prompt,actual_input=chat,input_ids=e.input_ids,sites=sites)
        return rows[key]
    for stage,keys in GROUPS.items():
        for f in FRAMES[stage]:
            for k in keys:
                for mode in ('name','formula'):
                    a,b,_=[add(k,mode,f,n,stage) for n in ('0',REF[k][3],'unspecified')]
                    pos=a['sites'][1]; assert a['sites']==b['sites'] and [i for i,(x,y) in enumerate(zip(a['input_ids'],b['input_ids'],strict=True)) if x!=y]==[pos]
                    pairs[f'{k}/{mode}/{f}']=[a['case_id'],b['case_id']]
            for n in ('0',REF[keys[0]][3],'unspecified'):add('anonymous','anon',f,n,stage)
    qs=list(rows.values());assert len(qs)==len({tuple(q['input_ids']) for q in qs})==58 and len(pairs)==16
    write_lines(OUT/'questions.jsonl',qs);save(OUT/'material.json',dict(references=REF,pairs=pairs,frames=FRAMES,groups=GROUPS,rules=RULE,sites=SITES,prior_exact_matches=0))
    p=read(previous.work()/'protocol.json');deps=dict(p['analysis']['selection']['deps'])
    for n in ('hydration_score.py','solid_form_test.py'):
        fl=ENTRY.with_name(n);deps[fl.relative_to(ROOT).as_posix()]=file_sha(fl)
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY);sel=dict(deps=deps,hashes={n:file_sha(OUT/n) for n in ('history.json','material.json')},rules=RULE)
    p=p|dict(title=TITLE,objective=WHY,principle=RULE['design'],hypothesis='在无档案粉末条件下两种盐正确换色、两种盐保色，并优于单因素固定色与实测对照。',alternatives=RULE['limits'],criteria=RULE['gate'],entrypoint_sha256=code,
     dataset=p['dataset']|dict(id=METHOD,case_count=len(qs),revision=sha,content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([GROUPS,FRAMES,pairs]),exposure=RULE['split']),
     acquisition=p['acquisition']|dict(seed=3218,entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest(parent.runtime_identity()),questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),capture=p['acquisition']['capture']|dict(readouts=SITES)),
     analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest([RULE,deps[ENTRY.with_name('hydration_score.py').relative_to(ROOT).as_posix()]]),selection=sel))
    parent.validate_plan(p);save(OUT/'protocol.json',p);print('frozen',len(qs),'questions',len(pairs),'one-token contrasts',flush=True)

def execute():
    import unaided_crop_native as native
    from hydration_score import score,finish
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rec=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rec/n for n in ('protocol.json','questions.jsonl','preflight.json')]+[OUT/n for n in ('material.json','history.json','registration.json')]:shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');qs=lines(w/'questions.jsonl');sel=p['analysis']['selection']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256'] and digest(p)==read(w/'preflight.json')['plan_sha256']
    assert read(rec/'review.json')['server_run_id']==read(w/'registration.json')['id'] and all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    answers=[];rows=[];files={};panels={}
    for stage in GROUPS:
        if stage=='transfer':assert len(panels['discovery']['pairs'])==8
        d=w/stage;d.mkdir(exist_ok=True);part=[q for q in qs if q['stage']==stage];write_lines(d/'questions.jsonl',part)
        print('Starting',stage,len(part),'questions',flush=True)
        with patch.object(native,'PARTS',SITES):native.collect(d,p)
        nr=read(d/'native.json');assert nr['positions']==SITES
        panels[stage]=score(stage,w,d,rows,files);answers.extend(lines(d/'native-answers.jsonl'))
        print(stage,'pairs scoring:',[bool(pair['correct']) for pair in panels[stage]['pairs']],flush=True)
    write_lines(w/'native-answers.jsonl',answers);write_lines(w/'case_results.jsonl',rows)
    save(w/'native.json',dict(files=files,positions=SITES));finish(w,rows,panels,p)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()

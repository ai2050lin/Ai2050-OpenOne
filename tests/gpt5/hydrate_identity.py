"""Freeze and run the bidirectional hydrate-label experiment on the original model."""
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
import os
import shutil
import sys

import hydration_colour as prior
from hydration_colour import ROOT,MODEL,REF,GROUPS,FRAMES,Client,checked_dir,read,save,lines,write_lines,digest,file_sha

OUT=prior.OUT.parent/'hydrate_label_identity_v1'
ENTRY=Path(__file__).resolve()
METHOD='split-hydrate-label-identity.v1'
TITLE='分栏盐名与水数能否双向确定水合物身份'
WHY='同一批具核验来源的盐，单独检验分栏物名与水数到完整化学名及完整名称到水数，并交叉改变无关架号，排查数字照抄。'
SITES=['first label end','second label end','question end','final input token']
WORDS={'0':'anhydrous','5':'pentahydrate','6':'hexahydrate'}
ASK=[
 ('A laboratory collection uses two composition fields to identify a sealed specimen. What is its complete English chemical name, including its hydration state? Write only the name. If the fields do not specify a unique form, reply Unknown.',
  'A sealed specimen is listed by chemical name. How many water molecules per formula unit are specified by the name? The shelf code is only a location. Write just the integer, or Unknown if the name does not specify it.'),
 ('A curator is transferring these composition fields onto a single label. Which full English chemical name explicitly identifies the material and its hydration state? Give only that name, or Unknown if the composition is incomplete.',
  'Which integer gives the number of waters of crystallization in the named specimen? Ignore the storage location. Respond with the integer alone, or Unknown if the name omits this information.'),
 ('The catalog keeps the salt identity and its structural water in separate fields. What full English chemical name should appear on the specimen alone? Explicitly identify its hydration state. Answer with a name only, or Unknown if the fields are incomplete.',
  'An inventory card lists the name of a pure material and its shelf. For the material on the card, what is its stoichiometric water count per formula unit? Return only an integer, or Unknown when the name leaves the hydration state open.')]
RULE=dict(design=WHY,split='Four previously exposed salts. Freeze all labels and complete names before model use. First test two five-water salts on frames 1,2. Test two separate six-water salts on frames 1,3 only after technical verification and scoring on discovery. No retuning on the held-out frame. Protected prior lockboxes stay unopened.',
    gate='Per salt require all eight specified forward names and all eight reverse integers correct, including every crossed shelf code. Report both directions separately. Controls: missing salt, missing count or reverse bare salt name must return Unknown in each eligible frame. Full gate also requires all these controls; separately report identity-only eligibility per salt and per exact representation/frame pairing with the older colour study. Both panels, all controls and the existing 24 independent pairs would be needed before intervention.',
    score='Forward full natural answer must be one accepted explicit chemical name. Bare salt gets salt-only, even on zero: anhydrous must be explicit. Independently score salt and specified water including mistaken opposite forms. Reverse requests one Arabic integer; number words reported as semantic-only. No colour answer or formula is requested; input and output format controls retained. Shelf integer copied matches exactly half of valid reverse trials; a hand-written salt dictionary plus hydration-prefix lookup can solve these tasks.',
    limits='Real material identity from previous source-checked specifications; naming and counting can use nomenclature rules alone. Same salt across frames and representations is repeated measurement. No new real salts or colours, no direct measurement of a storage site.')
def work():return Path(read(OUT/'work.json')['work'])
def fullname(k,n):
    base=REF[k][1]
    return ('anhydrous '+base) if n=='0' else (base+' '+WORDS[n])

def history(token):
    checked_dir(OUT,4*2**30,operation='检索水合物身份与数字归档')
    client=Client(token_file=token);hits=[];parents={}
    for field,term in [('method',METHOD),*(('q',s) for s in ('双向识别','结晶水','水合物','化学式','双向','数字','化学网络','分栏','粉末'))]:
        r=client.request('/runs?'+urlencode({field:term,'limit':60}))
        hits.append(dict(term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
    for d in (*prior.previous.PARENTS,prior.previous.work(),prior.work()):
        ack=read(d/'closeout.json');r=client.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==ack['receipt']
        hh={x['name']:x['sha256'] for x in r['artifacts']};names=('protocol.json','questions.jsonl','case_results.jsonl','native.json','material.json') if d==prior.work() else ('protocol.json','questions.jsonl','case_results.jsonl','native.json')
        assert all(file_sha(d/f)==hh[f] for f in names)
        parents[ack['run']]=dict(work=ack['work'],receipt=ack['receipt'],hashes={f:hh[f] for f in names})
    save(OUT/'history.json',dict(queries=hits,parents=parents,increment=WHY,coverage='Method/title metadata and receipt-verified open parents; no sealed case text read. Incomplete historical coverage.'))
    print([(x['term'],x['total']) for x in hits],flush=True)

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结双向辨认识别题')
    hist=read(OUT/'history.json');assert hist['queries'][0]['total']==0
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    old={tuple(q['input_ids']) for source in hist['parents'].values() for q in lines(ROOT/source['work']/'questions.jsonl')}
    materials=read(prior.work()/'material.json')['references'];assert materials=={k:list(v[:4])+[list(v[4]),list(v[5]),v[6]] for k,v in REF.items()}
    qs={};comparisons=[]
    def add(k,m,f,n,shelf,stage):
        key=f'{k}/{m}/{f}/{n}/{shelf}'
        if key in qs:return qs[key]
        if m=='reverse':
            text=fullname(k,n) if n!='unspecified' else REF[k][1]
            first,second='Chemical name: '+text,'Shelf code: '+shelf
        else:
            text=REF[k][1 if m=='name' else 2] if k in REF else 'unspecified'
            first,second='Salt identifier: '+text+'.','Water molecules per salt formula unit: '+n
        prompt=first+'\n'+second+'\n'+ASK[f][int(m=='reverse')]
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        e=tok(chat,add_special_tokens=False,return_offsets_mapping=True);p=chat.index(prompt)
        def at(pos):return next(i for i,(l,r) in enumerate(e.offset_mapping) if l<=pos<r)
        sites=[at(p+len(first.rstrip('.'))-1),at(p+len(first)+len(second)),at(chat.index('?',p)),len(e.input_ids)-1]
        assert sites==sorted(sites) and len(e.input_ids)+20<=128 and tuple(e.input_ids) not in old
        qs[key]=dict(case_id=key,family_id=k,obj=k,frame=f,mode=m,count=n,shelf=shelf,stage=stage,value=text,prompt=prompt,actual_input=chat,input_ids=e.input_ids,sites=sites)
        return qs[key]
    def match(a,b):
        assert a['sites']==b['sites'] and [i for i,(x,y) in enumerate(zip(a['input_ids'],b['input_ids'],strict=True)) if x!=y]==[a['sites'][1]]
        comparisons.append([a['case_id'],b['case_id']])
    for stage,salts in GROUPS.items():
        for f in FRAMES[stage]:
            for k in salts:
                water=REF[k][3]
                for m in ('name','formula'):
                    a,b,_=[add(k,m,f,n,'-',stage) for n in ('0',water,'unspecified')];match(a,b)
                for n in ('0',water):
                    a,b=[add(k,'reverse',f,n,s,stage) for s in ('0',water)];match(a,b)
                add(k,'reverse',f,'unspecified','0',stage)
            for n in ('0',water,'unspecified'):add('anonymous','anon',f,n,'-',stage)
    rows=list(qs.values());assert len(rows)==len({tuple(q['input_ids']) for q in rows})==98 and len(comparisons)==32
    write_lines(OUT/'questions.jsonl',rows);save(OUT/'material.json',dict(real_phase_sources=materials,full_names={k:[fullname(k,n) for n in ('0',r[3])] for k,r in REF.items()},rules=RULE,comparisons=comparisons,old_exact_matches=0))
    p=read(prior.work()/'protocol.json');deps=dict(p['analysis']['selection']['deps'])
    for n in ('hydrate_identity_score.py','hydration_colour.py'):
        f=ENTRY.with_name(n);deps[f.relative_to(ROOT).as_posix()]=file_sha(f)
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY);sel=dict(deps=deps,hashes={f:file_sha(OUT/f) for f in ('material.json','history.json')},rules=RULE)
    p=p|dict(title=TITLE,objective=WHY,principle=RULE['design'],family_ids=['crystal-identity','hydrate-name-count','object-identity-binding'],hypothesis='四种盐的双向身份及水数都能正确恢复，不受无关架号影响，并能在身份缺失时回答未知。',alternatives=RULE['limits'],criteria=RULE['gate'],entrypoint_sha256=code,
      dataset=p['dataset']|dict(id=METHOD,case_count=len(rows),revision=sha,content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([GROUPS,FRAMES,comparisons]),exposure=RULE['split']),
      acquisition=p['acquisition']|dict(seed=3219,entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest(prior.parent.runtime_identity()),questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in rows]),capture=p['acquisition']['capture']|dict(readouts=SITES)),
      analysis=p['analysis']|dict(method_version=METHOD,scoring_sha256=digest([RULE,deps[ENTRY.with_name('hydrate_identity_score.py').relative_to(ROOT).as_posix()]]),code_sha256=digest(deps),selection=sel))
    prior.parent.validate_plan(p);save(OUT/'protocol.json',p);print('Frozen',len(rows),'questions and',len(comparisons),'single-token contrasts',flush=True)

def execute():
    from hydrate_identity_score import score,finish
    import unaided_crop_native as native
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/n for n in ('protocol.json','questions.jsonl','preflight.json')]+[OUT/n for n in ('material.json','history.json','registration.json')]:shutil.copyfile(src,w/src.name)
    plan=read(w/'protocol.json');qs=lines(w/'questions.jsonl');sel=plan['analysis']['selection']
    assert file_sha(ENTRY)==plan['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==plan['dataset']['content_sha256'] and digest(plan)==read(w/'preflight.json')['plan_sha256']
    assert read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id'] and all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    outcomes=[];answers=[];files={};panels={}
    for stage in GROUPS:
        if stage=='transfer':assert panels['discovery']['primary']==32
        d=w/stage;d.mkdir(exist_ok=True);part=[q for q in qs if q['stage']==stage];write_lines(d/'questions.jsonl',part)
        print('Starting',stage,len(part),'questions',flush=True)
        with patch.object(native,'PARTS',SITES):native.collect(d,plan)
        panels[stage]=score(stage,w,d,outcomes,files);answers.extend(lines(d/'native-answers.jsonl'))
        print(stage,'joint names and counts',panels[stage]['hits'],'/',panels[stage]['primary'],flush=True)
    write_lines(w/'case_results.jsonl',outcomes);write_lines(w/'native-answers.jsonl',answers);save(w/'native.json',dict(files=files,positions=SITES))
    finish(w,plan,outcomes,panels)
if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()

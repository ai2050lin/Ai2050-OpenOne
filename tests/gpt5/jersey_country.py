"""Home-country cues and specific race identities on the frozen second question."""
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode
from urllib.request import Request
import json
import os
import re
import shutil
import sys
import jersey_colour as previous
from jersey_colour import ROOT,MODEL,Client,checked_dir,read,save,lines,write_lines,digest,file_sha,runtime_identity,validate_plan

OUT=previous.OUT.parent/'jersey_country_v1'
ENTRY=Path(__file__).resolve()
METHOD='unaided-race-identity-within-country.v1'
TITLE='同在意大利的两项赛事能否按赛事身份区分实物领骑衫'
WHY='复用环意、环法及缺线索的已测原场，只新增双海赛、环西和国家代称，检验具体赛事相对于国家与排名的净增量。'
TERMS=['Tirreno–Adriatico','Tirreno-Adriatico','双海赛','Vuelta a España','La Vuelta','环西','举办国','同国赛事','领骑衫']
REGISTRIES=['crystal_component_cross_v1','powder_full_name_v1','photo_colour_native_coverage_v1','dual_name_identity_colour_v1','sibling_colour_completion_capacity_v1','flickr_artifact_alias_capacity_v1']

def work():return Path(read(OUT/'work.json')['work'])

def history(token):
    checked_dir(OUT,4*2**30,operation='正式中心查询同国赛事及其他实物的已归档记录')
    c=Client(token_file=token);hits=[];counts={};archives={}
    for field,term in [('method',METHOD)]+[('q',s) for s in TERMS+['同类异色','物名异名','物体颜色','晶体身份']]:
        r=c.request('/runs?'+urlencode({field:term,'limit':80}))
        hits.append(dict(term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
        print(term,r['total'],flush=True)
    for dataset in ['jersey_colour_v1',*REGISTRIES]:
        base=OUT.parent/dataset;ack=read(base/'closeout.json');folder=ROOT/ack.get('work',str(base))
        if not (folder/'case_results.jsonl').exists():folder=base
        receipt=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert receipt['readback_verified'] and not receipt['missing_core_roles'] and receipt['receipt_sha256']==ack['receipt']
        files={r['name']:r['sha256'] for r in receipt['artifacts']}
        names=['case_results.jsonl','conclusion.json']
        if dataset=='jersey_colour_v1':
            names+=['protocol.json','questions.jsonl','native-answers.jsonl','native.json','jersey_score.py',*read(folder/'native.json')['files']]
        assert all(file_sha(folder/n)==files[n] for n in names)
        archives[dataset]=dict(run=ack['run'],receipt=ack['receipt'],review=receipt['evidence_status'],work=folder.relative_to(ROOT).as_posix(),hashes={n:files[n] for n in names})
    parent=archives['jersey_colour_v1'];snap=read(ROOT/parent['work']/'protocol.json')['acquisition']['model_snapshot']
    for term in TERMS:
        url=c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=term,source='case',snapshot=snap,limit=1,offset=1000000000))
        with c.http.open(Request(url,headers={**c.auth,'Accept':'application/json'}),timeout=50) as handle:r=json.load(handle)
        assert not r['items'] and r['visibility']=='authorized'
        counts[term]=dict(total=r['total'],omissions=r['omissions'])
    save(OUT/'history.json',dict(queries=hits,case_counts=counts,archives=archives,parent=parent,increment=WHY,limits='Indexed metadata and named open archives only, no lockbox opened. Omitted/private cases not ruled out.'))

NEW={'tirreno':'Tirreno-Adriatico','vuelta':'La Vuelta','italy':'an Italian race',
     'spain':'a Spanish race','france':'a French race'}
TARGET={**previous.TARGET,'tirreno':dict(gc='blue',points='cyclamen',youth='white'),'vuelta':dict(gc='red',points='green',youth='white')}
COUNTRY={'giro':'italy','tirreno':'italy','tour':'france','vuelta':'spain'}
URLS={'tirreno':'https://www.tirrenoadriatico.it/en/news/jonathan-milan-wins-stage-7-of-the-tirreno-adriatico-2025/',
    'tirreno_rules':'https://static2.tirrenoadriatico.it/wp-content/uploads/2025/02/tjinCcFqSlX2TyxiQPY5_280225-023954.pdf?app_v2=true%25252F%2F%2F',
    'vuelta':'https://www.lavuelta.es/en/news/2025/santini-unveils-leader-jerseys-and-three-unique-kits-celebrating-the-spirit-of-the-spanish-grand-tour/46228'}
RULE=dict(design='Use only old frame 2. Keep previous GC, points and youth role labels/definitions. Same 2025 adult men. Reuse the 21 exact Tour, Giro and unnamed controls. Freeze all 35 new questions before sampling. Spain is a transfer race. Country refers to the identity of a French/Spanish/Italian race, not every geographical stage location. No zero-context shirt nickname or answer term.',
    prediction='Each role form tested separately. Giro→Tirreno: pink→blue GC, cyclamen retained in points and white retained in youth. Retain a separately testable Tirreno increment: predict blue after naming Tirreno, correctly changing an incorrect Italy-only answer, in both role forms. Spain transfer: red/green/white. Compare the full standings with empirical country+role, country alone, named race alone, role alone, and neither. Track unequal answers and correct pairs separately.',
    gate='Joint Italy gate requires both endpoints hit all three roles in both forms and named beats the country+role fixed-answer maximum 5/6 and empirical country+role per form. Prior Giro GC and points errors are publicly known constraints; this joint comparison is descriptive. Prospective gates: new Tirreno and Vuelta must each identify all three roles in both forms. Italy-specific increment requires Tirreno GC blue and strict improvement on Italy-only in both forms. Report prospective gates even if old endpoint fails. If joint or transfer/identification gate fails or country cannot be separated, close this sports branch without neuronal interventions. Four races are not 24 independent identity pairs.',
    scoring='Use previous full English answer scoring, preserve raw and EOS. For a newly specified blue target, blue/light blue/azure/sky blue and blue-coloured are accepted, consistent with the official azzurra/blue. No expanded label changes previous scored cases. Other shades are retained as near or unclassified, no post hoc rescoring. Bounds from actual fixed mappings grouped by country, race, role, and country×role. Report missing baselines and repeats.',
    exposure='Previously read frame 2 and role words; only new race identities and country conditions are prospective here; two role forms are repeated measurements. No new aliases or independent templates claimed.',
    inventory='Verify named six open non-sports receipts, original row and summary hashes. Index reported positive and failed constraints; count an eligible independent same-class different-colour pair only if physical identities and aliases, no-hint model behaviour, family independence and scientific review are documented. Technical receipt alone cannot supply eligibility.')

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结同国赛与国家对照')
    hist=read(OUT/'history.json');parent=hist['parent'];old=ROOT/parent['work'];snap=read(old/'protocol.json')
    if hist['queries'][0]['total']:raise ValueError('Exact method already exists; inspect open run')
    for match in hist['queries'][1:9]:
        if match['items']:print('Metadata matches for review:',match['term'],match['items'],flush=True)
    native=read(old/'native.json');assert file_sha(previous.ENTRY.with_name('jersey_score.py'))==parent['hashes']['jersey_score.py']
    original=lines(old/'questions.jsonl');oldids={tuple(q['input_ids']) for q in original}
    qs=[dict(q,source_run=parent['run']) for q in original if q['frame']==1]
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    for race,label in NEW.items():
        for base in [q for q in qs[:21] if q['race']=='tour']:
            k=base['role'];prompt=base['prompt'].replace('Stage race: Tour de France.','Stage race: '+label+'.',1)
            assert prompt!=base['prompt'] and not re.search(r'\b(red|blue|green|pink|purple|white|yellow|cyclamen|ciclamino|rosa|azzurra|bianca)\b',prompt,re.I)
            chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);p=chat.index(prompt)
            def site(index):return next(i for i,(a,b) in enumerate(enc.offset_mapping) if a<=index<b)
            sites=[site(p+prompt.index('Stage race: ')+len('Stage race: '+label)-1),site(p+prompt.index('Award category: ')+len('Award category: '+base['rank'])-1),site(p+prompt.index('?')),len(enc.input_ids)-1]
            gen=snap['acquisition']['generation']
            assert sites==sorted(sites) and tuple(enc.input_ids) not in oldids and len(enc.input_ids)+gen['max_new_tokens']-1<=gen['width'],(race,base['case_id'],sites,len(enc.input_ids))
            target=TARGET.get(race,{}).get(k)
            qs.append(base|dict(case_id=base['case_id'].replace('tour/',race+'/',1),race=race,source_run=None,stage='new_transfer' if race=='vuelta' else 'new_discovery' if race=='tirreno' else 'country_control',expected=[target] if target else [],prompt=prompt,actual_input=chat,input_ids=enc.input_ids,sites=sites))
    fresh=[q for q in qs if not q['source_run']]
    assert len(qs)==len({tuple(q['input_ids']) for q in qs})==56 and len(fresh)==35
    write_lines(OUT/'questions.jsonl',qs)
    save(OUT/'material.json',dict(sources=URLS|previous.SOURCES,rules=RULE,targets=TARGET,countries=COUNTRY,position_names=native['positions']))
    deps={n:file_sha(ROOT/n) for n in [*snap['analysis']['selection']['deps'],'tests/gpt5/jersey_colour.py','tests/gpt5/jersey_country_score.py']}
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY);sel=dict(deps=deps,hashes={n:file_sha(OUT/n) for n in ('history.json','material.json')},rules=RULE)
    plan=snap|dict(title=TITLE,objective=WHY,principle=RULE['design'],hypothesis=RULE['prediction'],alternatives=RULE['exposure'],criteria=RULE['gate'],family_ids=['real-object-color','cycling-garment-role','same-country-events'],entrypoint_sha256=code,
        dataset=snap['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,questions_file_sha256=sha,case_count=len(qs),exposure=RULE['exposure'],split_manifest_sha256=digest([(q['case_id'],q['source_run'],q['stage']) for q in qs])),
        acquisition=snap['acquisition']|dict(seed=3223,entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in fresh])),
        analysis=snap['analysis']|dict(method_version=METHOD,selection=sel,code_sha256=digest(deps),scoring_sha256=digest([RULE,deps['tests/gpt5/jersey_country_score.py']])))
    validate_plan(plan);save(OUT/'protocol.json',plan);print('Frozen 35 new / 21 exact matches; primary same-country test and transfer.',flush=True)

def execute():
    from jersey_country_score import collect_results
    import unaided_crop_native as native
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/n for n in ('protocol.json','questions.jsonl','preflight.json')]+[OUT/n for n in ('history.json','material.json','registration.json')]:shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection'];qs=lines(w/'questions.jsonl')
    assert digest(p)==read(w/'preflight.json')['plan_sha256'] and file_sha(ENTRY)==p['entrypoint_sha256']
    assert file_sha(w/'questions.jsonl')==p['dataset']['content_sha256'] and read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id']
    assert all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    fresh=[q for q in qs if not q['source_run']];assert digest([q['input_ids'] for q in fresh])==p['acquisition']['inputs_sha256']
    scratch=w/'new';scratch.mkdir(exist_ok=True);write_lines(scratch/'questions.jsonl',fresh)
    print('Collecting 35 new questions; 21 archived originals skipped.',flush=True)
    with patch.object(native,'PARTS',previous.POSITIONS):native.collect(scratch,p)
    collect_results(w,scratch,p,qs)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()

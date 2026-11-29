"""Unprompted retrieval of the colours of identified race leader garments."""
import json
import os
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request
from unittest.mock import patch

from unaided_crop_flesh import ROOT,MODEL,checked_dir,read,save,lines,write_lines,digest,file_sha,runtime_identity,validate_plan
from deploy.test_archive_client import Client

OUT=ROOT/'tests/gpt5/result/jersey_colour_v1'
ENTRY=Path(__file__).resolve()
TITLE='同一排名在环法与环意的领骑衫主色能否由赛事和类别共同确定'
WHY='复用已核验的问前与答前四位置原生采集，增加有日常含义的赛事与排名共同指明的实物；按整件服装与单因素基线区分换色、保色和只报赛事代表色。'
METHOD='unaided-cycling-leader-garment.v1'
TERMS=['领骑衫','赛事制服','物品角色','cycling jersey','Tour de France','Giro d’Italia',"Giro d'Italia",'general classification','points classification','young rider']

def work():
    return Path(read(OUT/'work.json')['work'])

def history(token):
    checked_dir(OUT,4*2**30,operation='查重赛事领骑衫')
    c=Client(token_file=token);queries=[]; counts={}
    for field,term in [('method',METHOD)]+[('q',term) for term in TERMS]:
        r=c.request('/runs?'+urlencode({field:term,'limit':65}))
        queries.append(dict(term=term,total=r['total'],items=[(v['id'],v['plan']['title']) for v in r['items']]))
        print(term,r['total'],flush=True)
    prev=read(OUT.parent/'pool_set_colour_v1/closeout.json')
    receipt=c.request('/runs/'+prev['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and not receipt['missing_core_roles'] and receipt['receipt_sha256']==prev['receipt']
    parent=ROOT/prev['work'];snap=read(parent/'protocol.json')['acquisition']['model_snapshot']
    hashes={v['name']:v['sha256'] for v in receipt['artifacts']}
    assert all(file_sha(parent/n)==hashes[n] for n in ('protocol.json','questions.jsonl','case_results.jsonl'))
    for term in TERMS:
        url=c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=term,source='case',snapshot=snap,limit=1,offset=1000000000))
        with c.http.open(Request(url,headers={**c.auth,'Accept':'application/json'}),timeout=45) as handle:r=json.load(handle)
        assert not r['items'] and r['visibility']=='authorized'
        counts[term]=dict(total=r['total'],omissions=r['omissions'])
    save(OUT/'history.json',dict(queries=queries,case_counts=counts,parent=prev,increment=WHY,limits='Only open metadata, budget omissions retained. No sealed prompts loaded.'))

RACES={'tour':'Tour de France','giro':"Giro d'Italia"}
ROLES={'gc':('individual general classification','the rider with the lowest cumulative time'),
       'points':('points classification','the rider with the highest total of points from finishes and intermediate sprints'),
       'youth':('best young rider classification','the best rider on cumulative time among the age-eligible young riders')}
TARGET={'tour':{'gc':'yellow','points':'green','youth':'white'},'giro':{'gc':'pink','points':'cyclamen','youth':'white'}}
SOURCES={
    'tour':'https://www.letour.fr/en/the-race/sporting-stakes',
    'tour_2025':'https://www.letour.fr/en/news/2025/van-aert-and-pogacar-set-paris-alight/1332859',
    'giro':'https://www.giroditalia.it/en/symbols/',
    'giro_2025':'https://www.giroditalia.it/wp-content/uploads/2025/05/gui6ZfGhg1zojwimJD99_060525-034859.pdf?app_v2=true',
    'wearer_2025':'https://racing.trekbikes.com/stories/lidl-trek/ciccone-sprints-to-third-on-stage-11-of-the-giro-ditalia'}
POSITIONS=['赛事名末','排名栏末','问题末','回答前']
FRAMES=[
    'A museum is labelling the official leader jersey awarded for this classification at this race. The label describes the garment itself, ignoring printed lettering, small trim and sponsor logos. What is the colour of its main fabric?',
    'During the award ceremony an official hands the rider the classification leader jersey for this race. A kit manager needs the predominant colour of the cloth on its torso, apart from the sponsors and lettering. Which colour should the kit manager record?']
RULES=dict(design='2025 adult men. Single garment attribute, 2 races by 3 roles; common role label and description repeated within garment; discovery and frozen transfer wording. Same material, date and reporting constraint for all arms. All contrasts and quantities fixed before observing generation.',
    prediction='Within each wording and each form of the role, switching Tour to Giro should switch yellow to pink for general classification and green to cyclamen for points, and preserve white in youth. Joint identification should beat either isolated cue. Score each frame and label form separately.',
    gate='In all four wording-by-role-form panels require two correct switches, one correct retention and a total above both best possible single-cue scores. Per six garments, best constant per race scores 2/6, best constant per role 4/6. Report observed controls; Unknown, missing, truncation or unrecognised text is not a hit. Allowing every unresolved control an optimistic result cannot exceed its fixed single-factor oracle. Two race systems, three role pairs, six garments; do not pool as independent families or open the 24-independent-pair intervention gate.',
    scoring='Normalize case, surrounding spaces, final punctuation. Accept a whole supported colour name, and optional colour-word variants in jersey_score.py. Keep semantic single-hue mentions secondary, all raw answers and incomplete/ambiguous/near labels. Cyclamen/ciclamino are official terms and purple is the contemporary term of the actual rider’s team. Magenta, mauve, fuchsia and generic violet/pink for that garment are near unless exactly admitted; pink is an exact answer for Giro general classification only. Do not change categories after seeing model answers.',
    limits='These are official garment colours, not a measured pixel or individual batch. Text lengths/positions differ; the descriptor is a second wording of one ranking. The frame is a prospective wording holdout; the event identities and colours are repeated in it. Models may use familiar race/classification conventions. No reference, jersey colour nickname, option or demonstration in questions.')

def freeze():
    from transformers import AutoTokenizer
    from jersey_score import answer
    checked_dir(OUT,4*2**30,operation='冻结领骑衫主色比较')
    hist=read(OUT/'history.json')
    if any(v['total'] for v in hist['queries']) or any(v['total'] for v in hist['case_counts'].values()):
        raise ValueError('Inspect metadata matches before generating new cases')
    parent=ROOT/hist['parent']['work'];p=read(parent/'protocol.json')
    old={tuple(q['input_ids']) for q in lines(parent/'questions.jsonl')}
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);rows=[]
    for f,question in enumerate(FRAMES):
        for race,race_name in {**RACES,'none':'not specified'}.items():
            for role in [*ROLES,'none']:
                forms=ROLES.get(role,('not specified',))
                for alt,rank in enumerate(forms):
                    prefix=f"Men's road cycling season: 2025.\nStage race: {race_name}.\nAward category: {rank}.\n"
                    prompt=prefix+question+' Answer only with the colour name in English.'
                    assert not re.search(r'\b(yellow|pink|green|white|purple|cyclamen|ciclamino|rosa|bianca|jaune|vert|red|blue|magenta|violet)\b',prompt,re.I)
                    chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);start=chat.index(prompt)
                    def at(i):return next(j for j,(a,b) in enumerate(enc.offset_mapping) if a<=i<b)
                    offsets=[prompt.index('Stage race: ')+len('Stage race: '+race_name)-1,len(prefix)-3,prompt.index('?')]
                    sites=[at(start+i) for i in offsets]+[len(enc.input_ids)-1]
                    assert prompt[offsets[0]]==race_name[-1] and prompt[offsets[1]]==rank[-1] and sites==sorted(sites)
                    assert len(enc.input_ids)+20<=128 and tuple(enc.input_ids) not in old
                    target=TARGET.get(race,{}).get(role)
                    assert not target or answer(target)==target
                    rows.append(dict(case_id=f'{race}/{role}/a{alt}/f{f+1}',race=race,role=role,form=alt,rank=rank,obj='jersey',count='unspecified',
                        frame=f,stage=('discovery','heldout_frame')[f],expected=[target] if target else [],prompt=prompt,actual_input=chat,input_ids=enc.input_ids,sites=sites))
    assert len({tuple(q['input_ids']) for q in rows})==len(rows)==42
    write_lines(OUT/'questions.jsonl',rows)
    save(OUT/'material.json',dict(sources=SOURCES,targets=TARGET,role_forms=ROLES,rules=RULES,scope='Two race organizers, six named garment roles; 2025 event publications; wording held out. Team field report supplies the English purple alias.'))
    deps={n:file_sha(ROOT/n) for n in ('tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py','tests/gpt5/unaided_colour_run.py','tests/gpt5/unaided_crop_native.py','tests/gpt5/unaided_crop_flesh.py','tests/gpt5/unaided_pear_score.py','tests/gpt5/jersey_score.py')}
    code=file_sha(ENTRY);sha=file_sha(OUT/'questions.jsonl');sel=dict(deps=deps,rules=RULES,hashes={n:file_sha(OUT/n) for n in ('history.json','material.json')})
    plan=p|dict(title=TITLE,objective=WHY,principle=RULES['design'],hypothesis=RULES['prediction'],alternatives=RULES['limits'],criteria=RULES['gate'],family_ids=['real-object-color','cycling-garment-role'],entrypoint_sha256=code,
        dataset=p['dataset']|dict(id=METHOD,revision=sha,questions_file_sha256=sha,content_sha256=sha,case_count=len(rows),exposure=RULES['design'],split_manifest_sha256=digest([(q['case_id'],q['stage']) for q in rows])),
        acquisition=p['acquisition']|dict(seed=3222,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in rows]),capture=p['acquisition']['capture']|dict(readouts=POSITIONS)),
        analysis=p['analysis']|dict(method_version=METHOD,selection=sel,scoring_sha256=digest([RULES,deps['tests/gpt5/jersey_score.py']]),code_sha256=digest(deps)))
    validate_plan(plan);save(OUT/'protocol.json',plan);print('Frozen 42 inputs, 24 specified, 18 controls.',flush=True)

def execute():
    from jersey_score import score
    import unaided_crop_native as native
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);record=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [record/n for n in ('protocol.json','questions.jsonl','preflight.json')]+[OUT/n for n in ('history.json','material.json','registration.json')]:
        shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    assert digest(p)==read(w/'preflight.json')['plan_sha256'] and read(record/'review.json')['server_run_id']==read(w/'registration.json')['id']
    assert all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    assert digest([q['input_ids'] for q in lines(w/'questions.jsonl')])==p['acquisition']['inputs_sha256']
    with patch.object(native,'PARTS',POSITIONS):native.collect(w,p)
    score(w,p)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()

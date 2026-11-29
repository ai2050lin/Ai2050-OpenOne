"""Register the finite archive/season and disjoint-pair rules before acquisition."""
import json
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from urllib.parse import urlencode
import sys

from club_shirt_independent import get_rows, OUT as LAST, PARENT as FIRST
from club_shirt_material import read, save, file_sha, digest, validate_plan, Client, checked_dir

OUT=LAST.parent/'club_shirt_catalogue_v1'
METHOD='club-2018-home-shirt-contributor-catalogue.v1'
TITLE='统一具名球衣馆藏能为98家俱乐部补多少同联赛异色对'
WHY='在两轮原名册与11家合格俱乐部的基础上，首次统一查一个跨联赛具名实物目录，对98家分别记录索引覆盖、完整性、赛季、款式、出处和严格下界及含未知的上界。'
RULE=dict(scope='2018/19 five original domestic leagues, original 98 cases, one original by Old Football Shirts (oldfootballshirts.com); canonical English catalogue/team pages and public first-kit item metadata only. Existing official role/current/adjacent evidence retained. Source has a known previously seen Fiorentina s67503; not a blind confirmation. No login, translated mirrors, redistribution of full pictures, mass download or anti-bot bypass. Check published robots/terms, public metadata and visited page coverage first. If inaccessible report unknown.',
    negatives='Only exhaustive team seasonal/role listings with confirmed team and pagination may establish absence. Wrong season/away/keeper/special, duplicate physical shirt/author or external shop links cannot count. Identify each club by league and published aliases, do not infer from bare name similarity.',
    photos='If upper >=24 and lawful complete metadata are available: prioritize fixtures with opposite hue, matching parent official current/adjacent and neutral aliases, tie-break league and case ID. Open their regular home item and check visible full front, edition markers and source independence. Document links, retrieval status, hash if allowed, submitter public credit and item identity. Never infer colour from filename or nickname. Unknown official variants not positive.',
    bounds='Carry over 11 eligible and their 4 disjoint pairs. Per league with n possible clubs and largest confirmed hue count k, upper=min(floor(n/2),n-k), allowing optimistic independent colours for unknowns. A narrower bound requires explicit grounds; incomplete catalogue is unknown. No team twice. All original material, alias, independently corroborated same season regular torso and neighbouring season requirements remain. Separate lower and possible. Gate >=24 independently supportable pairs. No model run here.',
    stop='If legally inaccessible or coverage incomplete, preserve limitations and do not repeat blocked requests. If provably below 24 close this source; otherwise identify the next concrete, distinct evidence channel. No GPU without later separate preregistration.')
ENTRY=Path(__file__).resolve()

def rows(file,data):
    file.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data),encoding='utf8')

def register(token):
    checked_dir(OUT,64*2**20,operation=TITLE)
    c=Client(token_file=token)
    parents={}
    for d in (FIRST,LAST):
        old=read(d/'closeout.json')
        receipt=c.request('/runs/'+old['run']+'/receipt?verify=true')
        assert receipt['readback_verified'] and old['receipt']==receipt['receipt_sha256']
        parents[old['run']]=old['receipt']
    history=[]
    for field,key in [('method',METHOD)]+[('q',t) for t in ['Old Football Shirts','具名实物','独立实物','球衣','藏家供图','club shirt catalogue','s67503']]:
        hits=c.request('/runs?'+urlencode({field:key,'limit':100}))
        history.append(dict(query=key,field=field,total=hits['total'],items=[(r['id'],r['plan']['title']) for r in hits['items']]))
    save(OUT/'history.json',dict(queries=history,parents=parents,time=datetime.now(timezone.utc).isoformat(),increment=WHY))
    assert history[0]['total']==0,history[0]
    prior=get_rows(LAST,'case_results.jsonl')
    assert len(prior)==98 and sum(x['eligible'] for x in prior)==11
    rows(OUT/'questions.jsonl',[{k:x[k] for k in ['case_id','league','noun','alias','question','eligible','channels','missing']} for x in prior])
    frame=dict(rule=RULE,parents=parents,prior_hashes={n:file_sha(LAST/n) for n in ['case_results.jsonl','pairs.json','source-register.json','conclusion.json']})
    save(OUT/'frame.json',frame)
    old=read(LAST/'protocol.json'); code=file_sha(ENTRY); q=file_sha(OUT/'questions.jsonl')
    plan=old|dict(title=TITLE,objective=WHY,principle=RULE['negatives'],hypothesis='在相同分母和配对规则下，统一具名实物来源可能提高可核实的独立对数。',alternatives='整季馆藏未完整、来源重复或为非主场特别款、官方邻季原件缺失。',criteria=RULE['bounds'],entrypoint_sha256=code,
      dataset=old['dataset']|dict(id=METHOD,content_sha256=q,split_manifest_sha256=file_sha(OUT/'frame.json'),exposure='open catalogue availability and adjudication, prior Fiorentina example disclosed'),
      acquisition=old['acquisition']|dict(model_id='Public specimen provenance (CPU)',model_snapshot=digest(parents),inputs_sha256=q,code_sha256=code,seed=3244),
      analysis=old['analysis']|dict(method_version=METHOD,scoring_sha256=digest(RULE),selection=RULE,code_sha256=code))
    validate_plan(plan); save(OUT/'protocol.json',plan)
    pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'shirt-catalogue-'+digest(plan)[:18],'new_acquisition',WHY)
    save(OUT/'registration.json',reg);copyfile(ENTRY,OUT/'test.py')
    print(reg['id'],flush=True)

if __name__=='__main__':
    register(sys.argv[1])

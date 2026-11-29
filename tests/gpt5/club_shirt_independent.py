"""Freeze an incremental material review before opening any new shirt references."""
from pathlib import Path
from urllib.parse import urlencode
from datetime import datetime, timezone
import json
import shutil
import sys

from club_shirt_material import OUT as PARENT, ROOT, RULE, read, save, file_sha, digest, validate_plan, Client, checked_dir

OUT=PARENT.parent/'club_shirt_independent_v1'
METHOD='dated-club-home-shirt-independent-specimen.v1'
TITLE='独立实物和邻季官方记录能新增多少对可辨认的俱乐部主场上衣'
WHY='复用上一轮98个身份及逐件缺项，首次限于预定批次，用不同来源的单件或有署名比赛照片补当季实物，同时核常规款与邻季；报告同联赛不复用俱乐部的净增配对。'
TERMS=('俱乐部','球衣','比赛照片','比赛日','实穿','体育馆藏','home shirt','body colour','match worn','club identity','俱乐部简称','Fiorentina','Schalke','Nantes','Villarreal')
RULE2=dict(parent=RULE,batch='All Italian first-kit rows with one explicit basic hue in the parent, including Sampdoria even if alias missing; three already documented DE/ES/FR clubs plus the defending domestic champion in each (Bayern, Barcelona, Paris); England Arsenal and Everton whose parent records identify a specific missing body/edition classification. Complete all selected rows; preserve all remaining identities unchanged, mark not reviewed.',
    sources='Public first-party regular men’s outfield domestic first kit catalogue for current body/dominance and either adjacent season. Independent grading/auction of an identified original item (including with individual size, flaws, player or traceable lot), or independently authored dated in-game image with kit variant matched to the first shirt. Prefer individually described lot and text of the physical garment. Seek sources by club and season/role, omit desired hue from initial queries. Never presume home side wore first kit. Link canonical facts, quotes optional within publisher terms, no exhibit/sale photos republished. Restrict to sources whose origin can be checked. Retain unresolved, pooled or role-mismatched sources. An explicit documented second neutral name may satisfy an originally identical pair of names. Other parent material rules unchanged.',
    selection='Separate acquired factual support for official current, official adjacent, independent original specimen and second neutral identity. No new eligible case unless all four apply with identical torso colour, no unresolved conflicts in season/role/colour. Adjacent primary requirement applies to new admissions. Run date and provenance version preserved. Old admitted cases stay as baseline. Counts of changes by evidence type and disjoint pairs overall. Report a ceiling scoped to the fixed batch; no new Qwen or native field unless a different registered protocol after full material gate.',
    phases='metadata search, freeze and register, independent acquisitions, independent check of per-club channels and unweighted maximum disjoint pairs, index and playback, upload/readback. No change to previous 24-family and later behaviour gates.')
ENTRY=Path(__file__).resolve()

def get_rows(folder,name):
    return [json.loads(s) for s in (folder/name).read_text('utf8').splitlines()]

def write_rows(name,rows):
    (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),'utf8')

def register(token):
    checked_dir(OUT,96*2**20,operation=TITLE)
    client=Client(token_file=token)
    parent=read(PARENT/'closeout.json')
    receipt=client.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==parent['receipt']
    queries=[]
    for field,key in [('method',METHOD),*(('q',t) for t in TERMS)]:
        hits=client.request('/runs?'+urlencode({field:key,'limit':100}))
        queries.append(dict(field=field,query=key,total=hits['total'],items=[(r['id'],r['plan']['title']) for r in hits['items']]))
    save(OUT/'history.json',dict(queries=queries,parent=parent['run'],receipt=parent['receipt'],utc=datetime.now(timezone.utc).isoformat(),scope='metadata only, no closed material accessed'))
    assert not queries[0]['total'],queries[0]
    base=get_rows(PARENT,'case_results.jsonl')
    extras=['en/Arsenal FC','en/Everton FC','de/FC Schalke 04','es/Villarreal CF','fr/FC Nantes','de/Bayern München','es/FC Barcelona','fr/Paris Saint-Germain']
    names={r['case_id'] for r in base}
    assert set(extras)<=names, set(extras)-names
    selected=sorted(set(extras)|{r['case_id'] for r in base if r['league']=='it' and r['hue']})
    write_rows('questions.jsonl',[dict(case_id=r['case_id'],noun=r['noun'],alias=r['alias'],selected=r['case_id'] in selected,prior_eligible=r['eligible'],prior_missing=r['missing'],question=r['question']) for r in base])
    frame=dict(parent_run=parent['run'],parent_receipt=parent['receipt'],parent_files={n:file_sha(PARENT/n) for n in ['case_results.jsonl','pairs.json','conclusion.json','handbook-fields.json']},included=selected,rule=RULE2)
    save(OUT/'frame.json',frame)
    old=read(PARENT/'protocol.json')
    code=file_sha(ENTRY)
    p=old|dict(title=TITLE,objective=WHY,principle=RULE2['sources'],hypothesis='合规的独立实物与邻季记录会增加可区分的同联赛物对，原24对材料门保持。',alternatives='真实双色、来源同源、国内常规款与单场版不符、换季或缺名称，可能只有新线索，新增配对为零。',criteria=RULE2['selection'],entrypoint_sha256=code,
        dataset=old['dataset']|dict(id=METHOD,content_sha256=file_sha(OUT/'questions.jsonl'),split_manifest_sha256=file_sha(OUT/'frame.json'),exposure='open discovery based on audited parent; no model questions run'),
        acquisition=old['acquisition']|dict(model_id='External dated club and independent specimen records (CPU)',model_snapshot=digest(frame['parent_files']),inputs_sha256=file_sha(OUT/'questions.jsonl'),code_sha256=code,seed=3243),
        analysis=old['analysis']|dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE2),selection=RULE2))
    validate_plan(p);save(OUT/'protocol.json',p)
    pf=client.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=client.start(pf,'shirt-specimen-'+digest(p)[:18],'new_acquisition',WHY)
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py')
    print(reg['id'],selected,flush=True)

if __name__=='__main__':
    register(sys.argv[1])

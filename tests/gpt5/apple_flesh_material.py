"""Pre-register independent accession and fresh-flesh overlap, without model inference."""
from datetime import datetime,timezone
from pathlib import Path
from shutil import copyfile
from urllib.parse import urlencode
import sys
from bean_seedcoat_material import OUT as PREVIOUS,Client,checked_dir,read,save,rows,digest,file_sha,validate_plan

OUT=PREVIOUS.parent/'apple_flesh_overlap_v1'
ENTRY=Path(__file__).resolve()
METHOD='apple-flesh-independent-collection-overlap.v1'
TITLE='美英两个收藏的苹果果肉实测能否提供同用途异色品种对'
WHY='首次以美国FRTFLSHCOL逐份记录和英国NFC带出处的成熟果肉观测及中性别名求交集，检验同用途内真实品种身份能提供多少可配异色端点。'
US='https://npgsweb.ars-grin.gov/gringlobal/descriptordetail?id=115045'
UK='https://www.nationalfruitcollection.org.uk/'
RULE=dict(frame='All accessions visible in the official US FRTFLSHCOL tabular export for descriptor 115045; unique domestic apple cultivars separately from studies, accessions, clones, crabapple, wild, hybrid and ambiguous. Public UK National Fruit Collection apple index and accession/variety observations. Try official structured public files and first-party published alternatives if accessible. Never equate an incomplete API or search with a complete census. Previously exposed Linda and Collins are controls. No unrelated crop expansion.',
   colour='Freshly cut mature edible interior flesh of Malus domestica only. Freeze unequivocal USDA equal codes 1+1 white, 3+3 green, 4+4 yellow, 5+5 orange, 6+6 pink, 7+7 red. Rose red, cream or tinged, rings, greenish/yellowish white, under-skin, unripe, stored/browned and conflicting occasions get separate labels, never map by threshold adjustment. Cross-check coding against official definitions; report conflicts as unknown.',
   identity='Formal accession with accepted natural name and actually documented neutral synonym. No colour names in any question, translations, spelling variants, sport/parent, accession or marketing codes. Exact normalized official names to propose edges, manual homonyms, distinct names, pedigree and fingerprint where available. Extant collection confirms identity separately from phenotype. Same source quoted at two institutions is one observation.',
   selection='Compare uses within dessert, culinary, cider, or documented dual purpose as separate categories. Strict: two independent locally observed sources, same single basic colour at documented equivalent maturity and edible region, neutral names, unrelated lineages for disjoint pairs. Missing pedigree, geography, maturity or observed counterpart is unresolved. Separate lower and generous upper; unlabeled records unknown. No duplicate rows with swapped role. Require 24 independent pairs and 2x12 disjoint sets; no Qwen in this registered material run.',
   budget='Metadata first. If a full US file and UK index exist, normalize and join before opening cards. Prioritize the rarer basic colours whose existence can change the matching result, then same-use alternative endpoints. If full join missing, first examine published US single-colour rarity records and official cross-links plus UK Collins/Linda controls and named feasible same-use counterparts. Report exactly how many candidates/rows checked and scope of any bound, never claim global zero. Respect publication policies without changing agents to gain entry. Archive normalized facts and links only.',
   decision='If insufficient, identify binding requirement with a count and an actionable route tied to the same source/objects, not another synonym survey. Full native results, neural values and model answers absent. Preserve evidence of prior exposure and incompleteness.')
def register(token):
    checked_dir(OUT,100*2**20,operation=TITLE)
    client=Client(token_file=token);parent=read(PREVIOUS/'closeout.json')
    receipt=client.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==parent['receipt']
    if (OUT/'registration.json').exists():
        prev=read(OUT/'registration.json')['id']
        assert client.request('/runs/'+prev)['plan']['entrypoint_sha256']==file_sha(ENTRY)
        print(prev);return
    checks=[]
    for f,s in [('method',METHOD)]+[('q',x) for x in ('果肉','苹果','FRTFLSHCOL','Malus','Brogdale','GRIN','同用途','梨','成熟度','National Fruit Collection')]:
        q=client.request('/runs?'+urlencode({f:s,'limit':100}))
        checks.append(dict(field=f,term=s,total=q['total'],items=[(i['id'],i['plan']['title']) for i in q['items']]))
    assert not checks[0]['total']
    save(OUT/'history.json',dict(queries=checks,previous=read(PREVIOUS/'next-history.json'),parent=parent['run'],receipt=parent['receipt'],utc=datetime.now(timezone.utc).isoformat(),new_validation=WHY))
    old=read(PREVIOUS/'protocol.json')
    frame=dict(sources=[US,UK],previously_exposed=['Collins','Linda','US descriptor marginal totals'],rules=RULE,parent=parent['receipt'])
    save(OUT/'frame.json',frame)
    rows(OUT/'questions.jsonl',[dict(case_id='collections/apple-flesh',question='How many independent same-use pairs of culinary, dessert or cider apple cultivars with neutral aliases have different flesh colours confirmed by both living collections?',US=US,UK=UK)])
    code=file_sha(ENTRY);q=file_sha(OUT/'questions.jsonl')
    plan=old|dict(title=TITLE,objective=WHY,principle=RULE['colour'],hypothesis='在同用途的栽培苹果内，独立观察的鲜切果肉色能够为中性品种名提供超出用途先验的参照。',alternatives='具体馆藏不重合，记录为相同历史文献重引，或颜色限于皮下、储藏期、未熟果、同一芽变家族。',criteria=RULE['selection'],entrypoint_sha256=code,
        dataset=old['dataset']|dict(id=METHOD,content_sha256=q,split_manifest_sha256=file_sha(OUT/'frame.json'),exposure='public catalogues, prior exposed examples declared, open external material only'),
        acquisition=old['acquisition']|dict(model_id='USDA/NFC physical accession references (CPU only)',model_snapshot=digest(frame),inputs_sha256=q,code_sha256=code,seed=3246),
        analysis=old['analysis']|dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=RULE))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    pf=client.preflight(plan);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    registration=client.start(pf,'apple-flesh-'+digest(plan)[:18],'new_acquisition',WHY)
    save(OUT/'registration.json',registration);copyfile(ENTRY,OUT/'test.py')
    print(registration['id'],flush=True)

if __name__=='__main__':register(sys.argv[1])

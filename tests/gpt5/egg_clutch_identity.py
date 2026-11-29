"""Leave-clutch-out external ground-colour measurements from Australian songbirds."""
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlencode
from colour_request_join import BASE, ROOT, Client, checked_dir, digest, file_sha, read, save, validate_plan, write_lines

OUT=BASE/'egg_clutch_identity_v1'
TITLE='同科澳大利亚鸣禽的蛋壳底色能否从一窝预测另一窝'
METHOD='museum-eggshell-identity-transfer-across-clutches.v1'
WHY='用可核对的独立窝和产地，而非种均谱，比较同物种与近类的实际蛋壳底色跨窝预测，区分整蛋人工命名与分割后的底色。'

def history(token):
    checked_dir(OUT,256*2**20,operation='蛋壳跨窝独立预测查重')
    c=Client(token_file=token);queries=[]
    for k,v in [('method',METHOD),*(('q',x) for x in ['底色','跨窝','窝号','鸣禽','澳大利亚','蛋壳','近类预测','EvocolData','nvx0k6drf','egg clutch','SpotEgg','L’Herpinière'])]:
        j=c.request('/runs?'+urlencode({k:v,'limit':60}));queries.append(dict(query=v,total=j['total'],hits=[(x['id'],x['plan']['title']) for x in j['items']]))
    assert queries[0]['total']==0
    parent=read(BASE/'eggshell_source_audit_v1/closeout.json')
    ack=c.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert ack['readback_verified'] and ack['receipt_sha256']==parent['receipt']
    save(OUT/'history.json',dict(queries=queries,parent=parent['run'],receipt=parent['receipt'],review=ack['evidence_status'],increment=WHY,scope='Title, method and verified parent receipt; no sealed questions accessed.'))
    print('Centre check complete',flush=True)

if __name__=='__main__' and sys.argv[1]=='history':history(sys.argv[2])

RULE=dict(unit='One original ANWC catalogue lot is a clutch proxy. Link raw spectrum by anchored filename E[0-9]{5}, egg-letter and replicate number. Verify scientific name and location in SM1 and in Museum where available, preserve disagreements and any one-to-many identities. PhotoID belongs to lot, EggData source-row is a different identity without such key. Do not assign rows by order, matching RGB or duplicate species. Human overall appearance, camera background RGB excluding spots, and spectrometer percentages remain different. Report unique-lot-only possible photographic matches separately; no imputed rows in confirmatory comparisons.',
    spectral='AvaSoft file labels last column Transmittance (%); authors describe reflectance geometry deliberately avoiding heavily maculated regions. Preserve all original measurements and native detector grid. Interpolate 400..700 nm by 1 nm without extrapolation, retain negative and >100 values and report them. Average complete triplets 0001/0002/0003 per named egg-letter then equal egg-letter mean per lot; omit incomplete or duplicate scans from primary, retain diagnostic. Inspect dark/reference/sample formula against reported instrumental percentage; report departures without rewriting values. Use root mean squared spectral percentage-point distance. Descriptive range-limited D50 Lab for 3D only.',
    split='Taxonomy as published in EggData exact species-family; separate contemporary eBird exact matches and past CUB name exposure, no guessed synonym. Deterministic SHA256 salt au-egg-clutch-v1. For each species group lots by recorded site (rounded latitude and longitude to 0.01 deg), rank site IDs by hash of taxon and site, first is support, all other sites are evaluation. One-site taxa can supply a support but no held case. Evaluate only one museum, no across-museum claim. Exclude donors within 10 km of target; repeated eggs are not new clutches. Family hash first byte <51 discovery; remaining families confirm. No target-site outcomes for template tuning. Conditioning on support observations inside held families is a within-family retrieval task, not zero-shot species prediction.',
    prediction='For each evaluable target lot compare one support lot of its own species to one support lot of a different species. Use same genus if possible, else same family; require geographic separation on both arms. Pick donor pair minimizing absolute log distance ratio with a 1 km offset, then total distance, then stable catalogue codes. Score RMSE(competitor,target) minus RMSE(own,target) in percentage points. Also report classes separately, ratio <=2 sensitivity, wrong-sign cases, within/between-species RMSE. First average by species then by family. 95% whole-family bootstrap, 5000 replicates seed 3229. Require at least 24 independent confirm families, positive mean with lower bound >0 and positive lower bound in geo-matched sensitivity. Primary proxy cannot supply human colour names. Baseline identical input is zero by construction.',
    pairing='Select disjoint pairs with both taxa independently represented by >=2 sites, with complete ground spectra, one deterministic pair per family; require both-direction donor discrimination as separate diagnostic. For Qwen require original >=24 independent qualified same-class different-typical-colour pairs with traceable human ground-colour reference, two independent identities/names and old behaviour/prediction gates. Report physical capacity upper bound generously using all pairs before colour cues and human ground-label requirements. With too few families, no Qwen inference or intervention. Retain negative, unnamed, ambiguous and missing cases.')

def hashed(s):
    from hashlib import sha256
    return sha256(('au-egg-clutch-v1|'+s).encode()).hexdigest()

def fold(family):
    return ('discovery' if int(hashed(family)[:2],16)<51 else 'confirm') if family else 'unresolved'

def table(name,sheet):
    from egg_clutch_tables import sheets
    return dict(sheets(OUT/name))[sheet]

def freeze(token):
    import zipfile
    history=read(OUT/'history.json')
    src=read(OUT/'sources.json')|read(OUT/'spectra-source.json')
    for n in ['EvocolData.xlsx','SuppMattEvoCol.xlsx','cleaned-ttt-spec-files.zip']:
        assert src[n]['sha256']==file_sha(OUT/n)
    meta=table('SuppMattEvoCol.xlsx','SM1')[1:]
    photos=table('EvocolData.xlsx','EggData')[1:]
    meta_lots={r['B'].strip() for _,r in meta if r.get('B')}
    with zipfile.ZipFile(OUT/'cleaned-ttt-spec-files.zip') as z:
        tags=sorted({Path(n).name[:6] for n in z.namelist() if n.lower().endswith('.ttt')})
    qs=[dict(case_id='lot-'+i,unit='catalogue',source_id=i) for i in sorted(set(tags)|meta_lots)]
    qs += [dict(case_id='photo-row-'+str(i),unit='EggData row',source_id=i) for i,r in photos]
    write_lines(OUT/'questions.jsonl',qs);sha=file_sha(OUT/'questions.jsonl')
    deps={n:file_sha(Path(__file__).with_name(n)) for n in ['egg_clutch_tables.py','egg_clutch_score.py']}
    parent=BASE/'eggshell_source_audit_v1'
    for n in ['CIE_xyz_1931_2deg.csv','CIE_std_illum_D50.csv']:
        assert file_sha(parent/n)==read(parent/'readback.json')[n]
        shutil.copyfile(parent/n,OUT/n)
    taxa=file_sha(parent/'taxonomy.csv');assert taxa==read(parent/'source-files.json')['taxonomy.csv']['sha256']
    cub=BASE/'fresh_bird_identity_v1';assert file_sha(cub/'species.jsonl')==read(cub/'readback.json')['species.jsonl']
    sel=dict(rules=RULE,source=file_sha(OUT/'sources.json'),spectra=file_sha(OUT/'spectra-source.json'),directory=file_sha(OUT/'photo-directory.json'),deps=deps,taxonomy=taxa,cub=file_sha(cub/'species.jsonl'),hash_salt='au-egg-clutch-v1',families_before_scores=sorted({r['C'].strip() for _,r in photos if r.get('C')}))
    prior=read(parent/'protocol.json');code=file_sha(Path(__file__))
    acq=prior['acquisition']|dict(model_id='ANWC / Australian songbird eggs (external material, CPU)',model_snapshot=digest(src),questions_file_sha256=sha,inputs_sha256=digest([sha,sel]),entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest([sys.version,'numpy and standard library']),seed=3229,precision='published camera values and raw spectrometer measurements',capture=dict(layers=['external observations'],readouts=['lot spectrum','egg background camera RGB','geographic source'],boundary='ANWC collection; no Qwen inputs or outputs'))
    plan=prior|dict(title=TITLE,objective=WHY,principle=RULE['spectral'],criteria=RULE['prediction'],hypothesis='同种另一产地的独立窝比同属或同科其他种的窝更能预测留出蛋壳底色。',alternatives=RULE['unit'],entrypoint_sha256=code,execution_args=['analyse'],dataset=prior['dataset']|dict(id=METHOD,revision=digest(src),case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([qs,sel['families_before_scores'],RULE['split']]),exposure='Open study; identities and schema inspected, family and site rules frozen before colour scoring.'),acquisition=acq,analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'egg-clutch-'+digest(plan)[:18],'new_acquisition',WHY,history['parent']);save(OUT/'registration.json',reg)
    shutil.copyfile(__file__,OUT/'test.py');print(reg['id'],len(qs),flush=True)

if __name__=='__main__' and sys.argv[1]=='freeze':freeze(sys.argv[2])
if __name__=='__main__' and sys.argv[1]=='analyse':
    from egg_clutch_score import analyse
    analyse()

"""Independent human image labels and externally normed typical colours."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request
import json,shutil,sys
from colour_request_join import BASE,ROOT,Client,checked_dir,read,save,lines,write_lines,file_sha,digest,validate_plan

OUT=BASE/'normed_object_names_v1'
TITLE='人类对同一实物的两种命名能否补齐典型色物对'
METHOD='human-image-name-typical-colour-crosswalk.v1'
WHY='检验独立实物命名原表能否为已有颜色调查补充第二个同义物名，并在去除同类与曝光重复后形成近类异色对。'
def history(token):
    checked_dir(OUT,512*2**20,operation='正式查询实物命名与对应颜色')
    c=Client(token_file=token);terms=['THINGSplus','THINGS','图像命名','实际异名','概念对应','BOSS','典型色','同前缀属性请求','双真名'];hits=[]
    for field,t in [('method',METHOD),*(('q',t) for t in terms)]:
        j=c.request('/runs?'+urlencode({field:t,'limit':70}));hits.append(dict(query=t,total=j['total'],items=[(r['id'],r['plan']['title']) for r in j['items']]))
    old={}
    for tag,sub in [('fork','colour_identity_request_join_v1'),('coda','unaided_name_colour_memory_v1'),('human','human_feature_colour_material_v1'),('names','dual_name_identity_colour_v1')]:
        a=read(BASE/sub/'closeout.json');r=c.request('/runs/'+a['run']+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==a['receipt']
        files={v['name']:v['sha256'] for v in r['artifacts']};w=ROOT/a['work'] if a.get('work') else BASE/sub
        hashed={n:files[n] for n in ['case_results.jsonl','protocol.json','questions.jsonl','conclusion.json','identity-crosswalk.jsonl','request-forks.jsonl','sources.json'] if n in files};assert all(file_sha(w/n)==h for n,h in hashed.items())
        old[tag]=dict(run=a['run'],review=r['evidence_status'],receipt=a['receipt'],folder=w.relative_to(ROOT).as_posix(),files=hashed)
    private={};snapshot=read(ROOT/old['coda']['folder']/'protocol.json')['acquisition']['model_snapshot']
    for term in ['THINGSplus','THINGS','图像命名','BOSS']:
        url=c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=term,source='case',snapshot=snapshot,limit=1,offset=1000000000))
        with c.http.open(Request(url,headers={**c.auth,'Accept':'application/json'}),timeout=50) as f:j=json.load(f)
        assert not j['items'];private[term]=dict(total=j['total'],omissions=j['omissions'])
    save(OUT/'history.json',dict(queries=hits,private_metadata=private,parents=old,increment=WHY));print('Center records verified',flush=True)

if __name__=='__main__' and sys.argv[1]=='history':history(sys.argv[2])

RULE=dict(unit='Use public OSF jum2f original main-object free labels (nameability_label1). Never derive aliases from label2, forced choice, spelling-alternatives or overspecific labels collapsed by moreEdit. Per-image list is comma-separated. Both canonical and candidate need >=5 votes, >=3 distinct images and >=10% of valid free labels for that concept. No person-level joins. Report unparsed/missing counts and check list length against rated n. Each image counted once per form for coverage.',
    alias='Tie words to a single THINGS concept ID and exact WordNet-3.0 noun synset via published offset and sense label. Candidate must be a synonym in that synset, unique among WordNet noun senses, absent as a different THINGS concept, free of basic colour/shade cues, and genuinely differently named. Screen punctuation, spelling variants, prefixes/short forms, shared stems and high orthographic similarity. Report rejected strong responses separately. Canonical ambiguous in THINGS is a scope concern. Preserve polysemy and part/referent uncertainty.',
    color='External typical-colour baseline uses pinned CoDa published object rows (share >=.70 and lead >=.20), or human survey refs with >=70% agreement (Memory Colors >=8/11). Aggregate by source, exact normalized canonical or accepted alternate name only. Contradictory strong source colours retained and fail. Distinguish 1 vs >=2 agreeing independent sources. These are object-concept judgments, not image colours. Reference scope not explicitly resolved is an upper bound pending identity/part review.',
    pairs='Within one unambiguous immediate WordNet hypernym (ordinary nouns only), require two different reference modes, with both true names attested per endpoint. Count one pair per independent parent, disjoint identities, deterministic by ID. Compute counts under one-or-more references (liberal) and two-or-more (corroborated). Within a pair, guessing only the shared class can hit at most one of the two distinct typical colours. No Qwen forward, no model conclusion. Pre-exposed names, named subjects in the fork archive, published CoDa rows and fresh-not-proved cases distinguished. Scope-limited discovery cannot certify untouched confirmation. Threshold >=24 independently eligible pairs plus prior prediction gates for later intervention.')
def register(token):
    import gzip
    from hashlib import sha256
    from within_class_colour import WN_SHA
    from real_object_color_material import OUT as CO
    h=read(OUT/'history.json');s=read(OUT/'source-files.json');assert not h['queries'][0]['total']
    code=file_sha(Path(__file__));deps={n:file_sha(Path(__file__).with_name(n)) for n in ('things_names_score.py','things_names_source.py','within_class_colour.py')}
    observations=read(CO/'external-inventory.json')['files'];assert file_sha(CO/'model-objects.jsonl')==observations['model-objects.jsonl']
    assert file_sha(BASE/'within_class_color_v1/wordnet.zip')==WN_SHA
    with gzip.open(OUT/'local-object-ids.jsonl.gz','rt',encoding='utf8') as stream:qs=[dict(case_id=q['uniqueID'],name=q['Word'],synset=q['Wordnet ID4']) for q in map(json.loads,stream)]
    assert len(qs)==len({q['case_id'] for q in qs})==1854
    write_lines(OUT/'questions.jsonl',qs);sha=file_sha(OUT/'questions.jsonl')
    # OSF compressed cache timestamps can differ: pin upstream content identities.
    tables={x['file']:x['input']['hashes']['sha256'] for x in s['tables']}
    projections={}
    for name in tables:
        with gzip.open(OUT/name,'rb') as f:projections[name]=sha256(f.read()).hexdigest()
    sel=dict(rules=RULE,deps=deps,history=file_sha(OUT/'history.json'),sources=tables,local_projection_sha=projections,coda=observations['model-objects.jsonl'],wordnet=WN_SHA)
    old=read(ROOT/h['parents']['names']['folder']/'protocol.json')
    acq=dict(model_id='THINGSplus/CoDa/norms/WordNet (CPU; no model forward)',model_snapshot=digest([tables,sel['coda'],h['parents']]),
        tokenizer_sha256=WN_SHA,questions_file_sha256=sha,inputs_sha256=digest([sha,tables]),entrypoint_sha256=code,
        code_sha256=digest(deps),environment_sha256=digest([sys.version,'Python CPU']),seed=3225,precision='integer counts and float64',generation=dict(model_forward=False),capture=dict(layers=['external measurements'],readouts=['names','colours','parent'],boundary='human observations and archived case IDs'))
    p=old|dict(title=TITLE,objective=WHY,principle=RULE['alias'],criteria=RULE['pairs'],hypothesis='跨多张图片使用的同义物名能补齐 24 个类内异色物对。',alternatives=RULE['color'],entrypoint_sha256=code,execution_args=['analyse'],
        dataset=old['dataset']|dict(id=METHOD,revision=digest(tables),case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(qs),exposure='Published human norms; Qwen exposed and confirmation candidates counted separately. No sealed inputs inspected.'),
        acquisition=acq,analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'things-object-names-'+digest(p)[:18],'new_acquisition',WHY,h['parents']['fork']['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py');print(reg['id'],flush=True)
if __name__=='__main__' and sys.argv[1]=='register':register(sys.argv[2])
if __name__=='__main__' and sys.argv[1]=='analyse':
    from things_names_score import analyse
    analyse()

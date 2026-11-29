"""Join source-verified object identities with original colour/shape request forks."""
import json
import sys
import shutil
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request
from jersey_country import ROOT,Client,checked_dir,read,save,lines,write_lines,file_sha,digest,validate_plan

BASE=ROOT/'tests/gpt5/result'
OUT=BASE/'colour_identity_request_join_v1'
METHOD='unaided-verified-identity-request-fork-join.v1'
TITLE='真实双名和同类异色能否对齐已有颜色／形状同前缀原题'
WHY='首次按原题词元联结已开放的双名身份、同类异色实物和颜色／形状请求分叉，核验可重用的原生位置与缺失的对照。'
SOURCES={'3193':'unaided_name_colour_memory_v1','3194':'unaided_colour_shape_request_v1','3195':'unaided_request_discovery_pilot_v1',
    '3196':'unaided_colour_answer_audit_v1','3200':'unaided_bilingual_colour_pilot_v1','3203':'unaided_native_language_transfer_v1','3204':'unaided_dual_target_v1',
    '3496':'fresh_flower_names_v1/model','3497':'dual_name_identity_colour_v1','3498':'dual_name_identity_colour_v1/model',
    '3511':'fresh_suffix_pairs_v1','3216':'crystal_component_cross_v1','3527-source':'photo_colour_native_coverage_v1','3530':'jersey_country_v1'}
TERMS=['同前缀属性请求','物名末','提问后回读','近类异色','物名异名','双真名','颜色或形状','典型色','双标识','同物异名']

def history(token):
    checked_dir(OUT,512*2**20,operation='核对物名、属性请求与双名原档')
    c=Client(token_file=token);hits=[];records={};private={}
    for field,term in [('method',METHOD),*(('q',t) for t in TERMS)]:
        r=c.request('/runs?'+urlencode({field:term,'limit':60}))
        hits.append(dict(term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
    for key,path in SOURCES.items():
        base=BASE/path;close=read(base/'closeout.json');folder=ROOT/close['work'] if close.get('work') else base
        ack=c.request('/runs/'+close['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles'] and ack['receipt_sha256']==close['receipt']
        fs={a['name']:a['sha256'] for a in ack['artifacts']}
        for n in ['protocol.json','case_results.jsonl','questions.jsonl','conclusion.json']:
            assert file_sha(folder/n)==fs[n],(key,n)
        records[key]=dict(run=close['run'],receipt=close['receipt'],status=ack['evidence_status'],folder=folder.relative_to(ROOT).as_posix(),files=fs)
    snap=read(ROOT/records['3194']['folder']/'protocol.json')['acquisition']['model_snapshot']
    for t in TERMS[:5]:
        u=c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=t,source='case',snapshot=snap,limit=1,offset=1000000000))
        with c.http.open(Request(u,headers={**c.auth,'Accept':'application/json'}),timeout=50) as f:r=json.load(f)
        assert not r['items'] and r['visibility']=='authorized'
        private[t]=dict(total=r['total'],omissions=r['omissions'])
    save(OUT/'history.json',dict(queries=hits,records=records,metadata=private,increment=WHY,scope='Only named published parent artifacts. Phase 3527 is a summary, not a run; its primary archive is identified separately. Sealed records were not accessed.'))
    print('Verified',len(records),'receipts and source files. Exact method',hits[0]['total'],flush=True)

if __name__=='__main__' and sys.argv[1]=='history':history(sys.argv[2])

RULES=dict(primary='In the explicitly published 3194/3195 request pairs, require the same physical referent before a single color versus shape token, with identical prefixes, and compare exact native B20/B39 pre-request arrays. Record earliest changed input token, available sites and full raw responses. Do not re-fit existing readouts.',
    identity='Link exact normalized names to discovery-only 3496/3498 plant native prompts, 3216 open copper contrast, 3497 declared names and 3200 reviewed synonym candidates. Keep provenance, referent, uncertainty, part, stage and external colour. Shared strings are upper bounds only. Reuse of the same name or taxon across runs is one identity. Colour-only behavior requires both names over both previous phrasings correct by the original end-of-answer metric; count 3216 separately as formula/name.',
    gate='Count same-class different-colour pairs only after a common verified referent and part, two names per identity, both formulations complete and correct plus both request arms are present. Disjoint independently unexposed families >=24 and independent predictive gate before interventions. Only discovery recurrences here. No new inference, no unopened outcomes, no threshold changes. Methods-only Phase 3527 has no separate model run.')

def freeze(token):
    h=read(OUT/'history.json');assert not h['queries'][0]['total']
    for k,v in h['records'].items():
        assert file_sha(ROOT/v['folder']/'questions.jsonl')==v['files']['questions.jsonl']
    old=read(ROOT/h['records']['3194']['folder']/'protocol.json')
    q=[dict(case_id='sources/'+k,source_run=v['run'],original_questions=v['files']['questions.jsonl'],scope='published material only') for k,v in h['records'].items()]
    write_lines(OUT/'questions.jsonl',q)
    code=file_sha(Path(__file__));deps={n:file_sha(Path(__file__).with_name(n)) for n in ('colour_request_join_score.py','colour_request_join_view.py')}
    sha=file_sha(OUT/'questions.jsonl');sel=dict(rules=RULES,history=file_sha(OUT/'history.json'),deps=deps,raw_indices=[0,1257,5119])
    p=old|dict(title=TITLE,objective=WHY,principle=RULES['primary'],criteria=RULES['gate'],hypothesis='同一组开放原题能同时鉴别物体身份和属性请求分叉。',alternatives=RULES['identity'],
        entrypoint_sha256=code,execution_args=['analyse'],dataset=old['dataset']|dict(id=METHOD,revision=sha,case_count=len(q),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(q),exposure=RULES['gate']),
        analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,deps]),scoring_sha256=digest(RULES),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    parent=h['records']['3194']['run'];assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'identity-request-join-'+digest(p)[:18],'analysis_only',WHY,parent);save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py')
    print('Registered',reg['id'],flush=True)

if __name__=='__main__' and sys.argv[1]=='freeze':freeze(sys.argv[2])
if __name__=='__main__' and sys.argv[1]=='analyse':
    from colour_request_join_score import analyse
    analyse()

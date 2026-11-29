"""Freeze a public catalogue source audit before looking at its sentinel records."""
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode

from within_class_colour import Client, ROOT, checked_dir, digest, file_sha, read, save, validate_plan, write_lines

BASE = ROOT / 'tests/gpt5/result'
D = BASE / 'brick_colour_catalogue_pilot_v1'
FLICKR = BASE / 'flickr_artifact_alias_capacity_v1'
ABO = BASE / 'abo_type_colour_v1'
METHOD = 'brick-design-element-authored-label-pilot.v1'
WHY = '以预先指定的公开目录样件核查设计、颜色变体、跨库精确标识和独立命名的证据，补充 ABO 单目录配色及 Flickr 同框双名。'
CASES = ['3001','3002','3003','3004','3005','3020','3023','3001p17','s/3001s02']
RULE = dict(
    scope='Publisher and licence review plus nine purposive sentinel design identifiers. Pilot for source eligibility, never a population estimate. No model run, pixels, rendered-colour inference, private API keys or bulk inventories.',
    matching='Require explicit publisher cross-catalogue identity at exact design/variant granularity, traceable independently authored English descriptions that give distinct prompts, and an independently recorded design/element colour field. Same number, approximate spelling, alias of uncertain variant or rendering defaults are insufficient. Subpart and print identifiers remain separate.',
    access='Public official records only. Record endpoint, HTTP state, hash of bytes, bounded size, and licence for any re-used field. No copies of restricted source bodies to centre. Unknown publication scope, blocked request, or lack of common identity leaves the affected item unresolved. No private keys.',
    capacity='A successful sentinel warrants a separately registered, licensed full-capacity audit. Only a full audit with at least 34 disjoint families meeting frozen alias, exposure and colour gates could release a behavioural study. The nine sentinel records alone cannot estimate that count. Existing held objects stay sealed.',
    budget='CPU only, max 30 MiB transfer, 64 MiB new disk for this audit excluding browser temporary, dedicated D-drive check for replay. No GPU or new post-hoc eligibility thresholds.')


def register(token):
    checked_dir(D,64*2**20,operation='核对零件目录来源与旧商品材料')
    c=Client(token_file=token)
    terms=[('method',METHOD),('q','Rebrickable'),('q','LDraw'),('q','ABO'),('q','Flickr30K'),('q','商品配色')]
    queries=[]
    for field,value in terms:
        hits=c.request('/runs?'+urlencode({field:value,'limit':20}))
        queries.append(dict(term=value,total=hits['total'],runs=[r['id'] for r in hits['items']]))
    parents={}
    for f,work,names in [(ABO,ABO/'analysis',['conclusion.json','catalog-evidence.jsonl.gz','protocol.json']),
                          (FLICKR,FLICKR,['conclusion.json','source-prospects.json','protocol.json'])]:
        prev=read(f/'closeout.json')
        receipt=c.request('/runs/'+prev['run']+'/receipt?verify=true')
        assert receipt['readback_verified'] and receipt['receipt_sha256']==prev['receipt']
        hashes={a['name']:a['sha256'] for a in receipt['artifacts']}
        for name in names:
            assert hashes[name]==file_sha(work/name)
        parents[f.name]=dict(run=prev['run'],receipt=prev['receipt'],files={n:hashes[n] for n in names})
    history=dict(queries=queries,parents=parents,new_validation=WHY)
    if (D/'registration.json').exists():
        print('Already registered',read(D/'registration.json')['id']);return
    save(D/'history.json',history)
    if queries[0]['total']:raise ValueError('Existing matching centre study; inspect and reuse it first')
    questions=[dict(case_id=id,question='What independent source fields establish the design, colour variant and both English names?',split='public pilot') for id in CASES]
    write_lines(D/'questions.jsonl',questions)
    qhash=file_sha(D/'questions.jsonl');code=file_sha(Path(__file__))
    old=read(FLICKR/'protocol.json')
    plan=old|dict(title='Rebrickable 与 LDraw 的零件双名、配色与精确映射小样本核验',objective=WHY,
        principle=RULE['matching'],hypothesis='公开目录能为真实设计及其配色给出可复核的独立双名。',alternatives=RULE['access'],
        criteria=RULE['capacity'],entrypoint_sha256=code,execution_args=['measure'],family_ids=['real-object-color','object-alias-four-way'],
        dataset=dict(id=METHOD,revision='v1-fixed-sentinel-ids',case_count=len(CASES),content_sha256=qhash,questions_file_sha256=qhash,
                     split_manifest_sha256=digest(CASES),exposure='Purposive public diagnostic items. No old lockbox opened.'),
        acquisition=old['acquisition']|dict(model_id='Public part-catalogue metadata (CPU, no LLM)',model_snapshot=digest(CASES),
            tokenizer_sha256=digest('literal design ID, no tokenizer'),entrypoint_sha256=code,code_sha256=code,inputs_sha256=qhash,
            seed=3192,precision='literal text and exact identifiers',generation=dict(model_forward=False),
            capture=dict(layers=['catalogue source'],readouts=['part design','published English label','element colour'],
                boundary='Exact named design or named subpart; each external catalogue is attested separately.')),
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=dict(rules=RULE,sentinels=CASES,history=file_sha(D/'history.json')),
                      required_artifact_roles=['questions','results','case_results','evidence']))
    validate_plan(plan);save(D/'protocol.json',plan)
    pf=c.preflight(plan);save(D/'preflight.json',pf)
    reg=c.start(pf,'brick-catalogue-'+digest(plan)[:18],'new_acquisition',WHY,parents[FLICKR.name]['run'])
    save(D/'registration.json',reg);shutil.copyfile(__file__,D/'test.py')
    print('Queries',[(q['term'],q['total']) for q in queries],'verified parents',list(parents),'registered',reg['id'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='measure':
        from brick_colour_evidence import measure
        measure()

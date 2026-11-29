"""Frozen three-species completion of the unobserved species' old write."""
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys
from species_write_transfer import OUT as PARENT, PARENT as PRIOR, RAW
from colour_unit_community import BASE,Client,checked_dir,digest,file_sha,read,save,validate_plan

OUT=BASE/'flower_missing_corner_v1'
TITLE='不给目标物种的旧写入，另三种能否补齐第四种的选词'
WHY='3239使用目标物种自己的两问写入。现在仅用另外三个物种的两问，比正确加法、两种等预算负号错位和可见目标的参照，分别检验优越性及实用等价。'
METHOD='qwen14b-flower-three-donor-missing-corner.v1'
NEW=('add','minus_genus','minus_epithet')
BASELINES=('same','genus','frame','pre')
SIGNS=((1,1,-1),(-1,1,1),(1,-1,1))
DEPS=('flower_corner_measure.py','flower_corner_score.py','colour_net_token_score.py')
RULE=dict(material='Use only 48 previously open families, four taxa and six frames. 24 confirm families, four target taxa times F3-F6 = 384 endpoints. All four directions treated as repeated within family. Fixed donor order G=same genus other epithet, E=other genus same epithet, N=other genus other epithet. At F1/2 take each donor mean native net-write u=y-h. No old own-target writes or y at target or target-frame neighbours used in new predictors. Only target h, the six old donor writes, and the common discovery-only frame correction from 3239. No new full forward, material, exact-identity lockbox or training.',
 forecast='New arms G+E-N, -G+E+N, G-E+N. Coefficient sum one and squared coefficient norm three in all three, same donor budget and wording correction. Compare parent same-taxon (privileged), genus, frame and pre. Compare in float64 update RMSE and BF16 forecast through actual final norm/head for full-vocabulary KL, original token probability/rank and deterministic and inclusive top1. Freeze donors, forecasts and hashes before opening any scores. Reference is exact BF16 y replay verified against 384 archived complete replay vectors, stored native ID/logZ/eleven groups at <=1e-4; archive lacks original native per-token logits. Failures retained, claims conditional on all qualifying.',
 superiority='Each of KL and update RMSE separately: at least 5% reduction versus genus, frame and EACH of two equal-budget sign controls; all four wording means positive against each, one-sided lower bound >0 with family bootstrap 10000 draws seed3240, alpha=.05/4 per comparator within metric. Accuracy separately needs positive lower bound and every frame positive against all four. Report cases where same genus or wrong sign wins and external mismatches. No selecting favorable signs on held data.',
 equivalence='Privileged own-target baseline from 3239. Predeclared practical equivalence for KL and update RMSE separately requires full family-bootstrap two-sided 95% interval of ratio mean(add)/mean(same) within [0.95,1.05], and all four frame ratios within that interval. For deterministic top-1 use difference add minus same, CI and each frame within ±0.02. Ratios use paired family bootstrap means, not ratios per row. Report any tested direction and interval even if superiority fails. No equivalence inferred from a nonsignificant difference.',
 scope='Report unique pre/post changes, ties, external right/wrong, prior strict shared first-word subset and 0/24 physical gate. Need >=8 changing families in each frame for subgroup inference. Persist all errors, donor components and raw actual plus per-frame correction in 3D. The four corners share the same interaction contrast up to sign; cannot count independent interactions four times. Three-donor coefficients have more squared weight than single donor, propagate and may cancel or amplify donor errors. Do not interpret field-level prediction as causal semantic composition. Single CUDA readout, batch eight, <3 GiB GPU, storage 1 GiB.')
RULE['sensitivity']='Descriptive fixed diagnostic: between F1 and F2 difference in each donor write dG,dE,dN, squared norm of dG+dE-dN vs sum of three squared norms and cross term, one value per family and target taxon. Frame differences are observed wording effects, not iid measurement noise. No extra selection gate.'
FILES={PARENT:('protocol.json','questions.jsonl','case_results.jsonl','native-endpoints.npz','predictions.npz','endpoint-scores.jsonl','lookup.json','readout.json',*(f'new-reference-{i:02d}.npz' for i in range(6))),PRIOR:('weight-identity.json',*(f'reference-logits-{i:02d}.npz' for i in range(6))),RAW:('conclusion.json',)}

def history(token):
    checked_dir(OUT,2**30,operation=TITLE)
    client=Client(token_file=token);queries=[]
    for field,t in [('method',METHOD),*(('q',v) for v in ('四格','缺角','四格补全','加法','补齐','种加词','三种物种','跨问法交互','双重差','assembly','净写入')),('method','assembly.v2')]:
        q=client.request('/runs?'+urlencode({field:t,'limit':100}))
        queries.append(dict(query=t,total=q['total'],hits=[(x['id'],x['plan']['title']) for x in q['items']]))
    parents={}
    for d in FILES:
        close=read(d/'closeout.json');ack=client.request('/runs/'+close['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and ack['receipt_sha256']==close['receipt']
        parents[d.name]=dict(run=close['run'],receipt=close['receipt'],files={x['name']:x['sha256'] for x in ack['artifacts']})
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY))
    print([(q['query'],q['total']) for q in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    for d,fs in FILES.items():
        assert all(file_sha(d/n)==h['parents'][d.name]['files'][n] for n in fs)
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    old=read(PARENT/'protocol.json');code=file_sha(Path(__file__));deps={n:file_sha(Path(__file__).with_name(n)) for n in DEPS}
    p=old|dict(title=TITLE,objective=WHY,hypothesis='隐去目标旧响应后三供体加法能超越属名与错号对照，并逼近可见整名的预测。',alternatives='属名即够、三份供体的问法误差、整名特有响应、最后读出和外部参照不同。',
       principle=RULE['forecast'],criteria=RULE['superiority']+RULE['equivalence'],entrypoint_sha256=code,dataset=old['dataset']|dict(id=METHOD,exposure=RULE['material']),
       analysis=dict(method_version=METHOD,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),
           selection=dict(rules=RULE,deps=deps,parents={k:v['receipt'] for k,v in h['parents'].items()},history=file_sha(OUT/'history.json')),
           required_artifact_roles=['questions','case_results','native_field','results']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    r=c.start(pf,'flower-corner-'+digest(p)[:18],'analysis_only',WHY,h['parents'][PARENT.name]['run'])
    save(OUT/'registration.json',r);shutil.copyfile(__file__,OUT/'test.py');print(r['id'])

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        p=read(OUT/'protocol.json');assert read(OUT/'registration.json')['id'] and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==sha for n,sha in p['analysis']['selection']['deps'].items())
        from flower_corner_measure import run
        run(p)

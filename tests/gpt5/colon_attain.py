"""Test scalar feasibility on four frozen pilot trajectories only."""
import argparse, shutil
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
import numpy as np
from colon_source_dose import D as PARENT, Client, file_sha, read, rows, write_rows, save, digest, checked_dir, ROOT, runtime_identity, validate_plan

D=PARENT.parent/'colon_attainability_v1'
METHOD='unaided-colon-bf16-attainability.v1'
TITLE='四道冒号试跑在原生残差上能否同时达到给定幅度和方向'
WHY='补存四道已公开失败题在原有轨迹上的绝对残差基值与端点，枚举标量舍入区间，区分旧搜索遗漏、严格不可达和未定。'
RULE=dict(material='Only four exposed Phase 3560 discovery pilot cases in original order, identical 12x64, all 40 layers and three actual source trajectories. Do not open unused prompts. No new semantic effect.',
    operator='For every finite nonnegative FP32 scalar s from 0 to 1 inclusive, FP32 multiply s*d, FP32 add to BF16 r widened, BF16 RNE, FP32 difference. Preserve separate eager ops; rotated d as archived, store actual unrotated masked endpoint too. Multiplication and addition have no fusion. Fixed old trajectory only.',
    checks='Require old natural source and delivered vectors, five BF16 vocabularies per item, flags, norms, angles bit exact, first ID 25. Verify old eleven-search outputs against saved coordinates and independent reconstruction; check at independent fixed scales on CUDA. Validate certificate search on a small exhaustively enumerable instance with witnesses and failures before real analysis.',
    proof='Full ordered FP32 bit domain [0,0x3f800000]. Find monotone endpoint norm brackets per ray. Certify impossibility with a strict gap even after relaxing true L2 interval by 0.2%, or cover enlarged dose-compatible scalar interval with subinterval cosine upper bounds using monotonic absolute displacement coordinates; cosine error allowance .003. Predeclared BFS budget 96 intervals per ray, seed-free, no conclusion from grid failure. Record exact integer ranks/rational scalar witnesses and original vs missed local witnesses. Old relative/absolute .10/.01, cos .95, no extrapolation, 24 active layers, total L2 gate unchanged. Joint yes requires all layer-wise arm agreements plus cumulative conditions on actual witnessed vectors on fixed states, otherwise unknown unless a certified failing ray excludes the whole case. Report searched, coverage and missing.',
    budget='4 cases, 480 rays, all 5120 coordinates. One GPU at a time; 8 minute target GPU, up to 15 minutes CPU verification, 256 MiB storage estimate plus 1 GiB temporary overhead. Synthetic unit checks separate from scientific results; no rerun of holdout or new search for better thresholds.'
)

def search(token):
    checked_dir(D,2*2**30,operation=TITLE);c=Client(token_file=token);queries=[]
    for field,term in [('method',METHOD)]+[('q',x) for x in ('舍入台阶','标量缩放','原生剂量','等幅改变','冒号位置')]:
        r=c.request('/runs?'+urlencode({field:term,'limit':100}));queries.append(dict(field=field,term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
    parent=read(PARENT/'closeout.json');rc=c.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert rc['readback_verified'] and parent['receipt']==rc['receipt_sha256'] and not rc['missing_core_roles']
    sha={v['name']:v['sha256'] for v in rc['artifacts']}
    for name in ('protocol.json','capture.json','pilot-cases.jsonl','pilot-fields-000.npz','pilot-vocab-000.npz','next-history.json','reference-runtime.zip','colon_source_native.py'):
        assert file_sha(PARENT/name)==sha[name]
    with np.load(PARENT/'pilot-fields-000.npz') as z:fields={k:list(z[k].shape) for k in z.files}
    assert set(fields)=={'write','stats','flags','ids'} and fields['write'][2]==6
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parent=parent['run'],receipt=parent['receipt'],hashes=sha,old=read(PARENT/'next-history.json'),fields=fields,reason=WHY))
    print([(x['term'],x['total']) for x in queries],fields)

def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    h=read(D/'history.json');assert not h['queries'][0]['total']
    q=[{k:r[k] for k in ('case_id','noun','family','sense','split','prompt','first','input_ids','tau','span','context_span','target','rival','target_colour','rival_colour','parent_index','first_verified')} for r in rows(PARENT/'pilot-cases.jsonl')]
    assert len(q)==len(set(r['family'] for r in q))==4 and all(r['split']=='discovery' for r in q)
    write_rows(D/'questions.jsonl',q);save(D/'frame.json',dict(rules=RULE,ids=[r['case_id'] for r in q]))
    names=('colon_attain.py','colon_attain_native.py','colon_attain_solver.py','colon_source_native.py','colon_reread_native.py')
    ds={n:file_sha(Path(__file__).with_name(n)) for n in names};assert ds['colon_source_native.py']==h['hashes']['colon_source_native.py']
    p=read(PARENT/'protocol.json');qh=file_sha(D/'questions.jsonl');entry=file_sha(Path(__file__))
    plan=p|dict(title=TITLE,objective=WHY,hypothesis='旧四题的全层共同剂量和方向条件中有原生标量舍入导致的不可达点。',principle=RULE['operator'],alternatives='有限搜索遗漏允许的标量，或误差界不足以作判断。',criteria=RULE['proof']+RULE['checks'],entrypoint_sha256=entry,execution_args=['run'],family_ids=[r['family'] for r in q],
        dataset=p['dataset']|dict(id=METHOD,case_count=4,questions_file_sha256=qh,content_sha256=qh,split_manifest_sha256=file_sha(D/'frame.json'),exposure=RULE['material']),
        acquisition=p['acquisition']|dict(code_sha256=digest(ds),entrypoint_sha256=entry,inputs_sha256=digest([r['input_ids']+[25] for r in q]),questions_file_sha256=qh,environment_sha256=digest(runtime_identity()),capture=p['acquisition']['capture']|dict(boundary=RULE['operator'])),
        analysis=p['analysis']|dict(method_version=METHOD,selection=RULE|dict(versions=ds,parent=h['receipt']),scoring_sha256=digest(RULE['proof']),code_sha256=digest(ds)))
    validate_plan(plan);save(D/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'colon-attain-'+digest(plan)[:18],'new_acquisition',WHY);save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py');print(reg['id'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['search','freeze','run']);p.add_argument('--token-file');a=p.parse_args()
    if a.stage=='run':
        from colon_attain_native import run
        run()
    else:{'search':search,'freeze':freeze}[a.stage](a.token_file)

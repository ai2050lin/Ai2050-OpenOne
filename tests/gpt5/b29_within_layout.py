"""Freeze and register an extended-layout transfer using the previous whole-vocabulary controls."""
from datetime import datetime,timezone
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from b29_colour_cache import ROOT,R,D as PARENT,SRC,MODES,read,rows,write_rows,save,file_sha,digest,validate_plan,Client,checked_dir,runtime_identity,RULE

D=R/'b29_within_layout_v1'
METHOD='unaided-b29-within-layout-cache.v1'
TITLE='同一延长前缀中，提示末位的十层键值能否复现物名阻断对第二词的作用'
WHY='只补上回缺失的同布局供体和接收复核。原题、共同首 ID、三个完整词表参照和历史失败均复用。先校准审查题，再检查第二词来源特异性。'
ARMS=('native','head_full','rotate_full')
RULES=dict(scope=RULE['material'],endpoint=RULE['endpoint'],
    design='Identical extended prefix, true last prompt at -2, generated token fixed at -1; original fixed 12x64 BF16 kernels. Donors are extended-layout native, B29H14 noun masked, B29 postattention signed rotation. Before B30..39 receiver calculation snapshot actual donor K after RoPE, raw V at -2, separately enforce exact equality of all earlier visible donor KV with native. Copy the donor position into pristine receivers, evolving only generated token; preserve its own KV and other positions. Physical restore writes edited then original; sham self writes. Compare independent parent complete extended-layout logit fields native/head_full/rotate_full bitwise; compare native/restored/noop/native_cache and each edited cache vs direct full bitwise.',
    dose='Require parent first calibration, dose minimum .01, control/edited residual norm ratio [.90,1.10] in each layout. Capture both actual extended-layout L2 and parent prompt-only L2; differences across layouts are descriptive since authoritative comparators are actual extended-layout perturbations. Numerics and historical eleven-colour calibration retained.',
    pilot='Use first three historically audit case IDs in original question order, with padding duplicates and each case occupying its original row index modulo 12. Stop before remaining material if any predeclared numeric check fails. Save obtained raw arrays, missing cases and earliest divergence. No tuning from pilot. If all pass, original 78 questions in their original batch sizes and order, audit repeats count once. Actively reconstruct two routes on separate receiver tensors. For each layer record at new token earliest mismatch in block output and record existing prefix KV drift. A scientific claim requires both original 27 green/1 nouns and its historical 18-noun holdout to pass, with unchanged rule. No held-out novelty versus older research.')
def history(token):
    checked_dir(D,1536*2**20,operation=TITLE)
    c=Client(token_file=token)
    h=[]
    for field,term in [('method',METHOD)]+[('q',s) for s in ('同一布局','同布局供体','缓存移植','B29/H14','第二词')]:
        r=c.request('/runs?'+urlencode({field:term,'limit':100}))
        h.append(dict(field=field,term=term,total=r['total'],items=[(v['id'],v['plan']['title']) for v in r['items']]))
    parent=read(PARENT/'closeout.json');rc=c.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert rc['readback_verified'] and rc['receipt_sha256']==parent['receipt']
    hashes={v['name']:v['sha256'] for v in rc['artifacts']}
    for n in ['questions.jsonl','protocol.json','frame.json','capture.json','first-step.json','case_results.jsonl','next-history.json',*read(PARENT/'capture.json')['files']]:
        assert file_sha(PARENT/n)==hashes[n]
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=h,parent=parent['run'],receipt=rc['receipt_sha256'],artifacts=hashes,previous=read(PARENT/'next-history.json'),added=WHY))
    print([(s['term'],s['total']) for s in h])
def register(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    h=read(D/'history.json');assert h['queries'][0]['total']==0
    copy=('questions.jsonl','first-step.json')
    for f in copy:shutil.copyfile(PARENT/f,D/f)
    cases=rows(D/'questions.jsonl');ids=[q['case_id'] for q in cases if q['panel']=='audit'][:3]
    assert len(ids)==3 and len(cases)==78
    save(D/'frame.json',dict(parent=read(PARENT/'frame.json'),pilot=ids,rules=RULES))
    dep=['b29_within_layout.py','b29_within_native.py','b29_cache_native.py','b29_cache_metrics.py','b29_colour_cache.py','b39_colour_continuation.py','real_object_color_atlas.py']
    paths=['tests/gpt5/'+s for s in dep]+['tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']
    versions={s:file_sha(ROOT/s) for s in paths}
    p=read(PARENT/'protocol.json');entry=file_sha(Path(__file__))
    plan=p|dict(title=TITLE,objective=WHY,principle=RULES['design'],criteria=RULES['pilot']+' '+RULES['dose']+' '+RULES['endpoint'],
        entrypoint_sha256=entry,execution_args=['collect'],
        dataset=p['dataset']|dict(id=METHOD,split_manifest_sha256=file_sha(D/'frame.json')),
        acquisition=p['acquisition']|dict(code_sha256=digest(versions),entrypoint_sha256=entry,environment_sha256=digest(runtime_identity()),
            capture=dict(layers=list(range(29,40)),targets=['B29/H14'],readouts=['penultimate extended token','last extended token'],boundary=RULES['design'])),
        analysis=p['analysis']|dict(method_version=METHOD,selection=RULES|dict(versions=versions,parent=h['receipt']),code_sha256=digest(versions)))
    validate_plan(plan);save(D/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'b29-within-'+digest(plan)[:18],'new_acquisition',WHY);save(D/'registration.json',reg)
    shutil.copyfile(Path(__file__),D/'test.py');print(reg['id'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='collect':
        from b29_within_native import collect
        collect()
    else:{'search':history,'register':register}[sys.argv[1]](sys.argv[2])

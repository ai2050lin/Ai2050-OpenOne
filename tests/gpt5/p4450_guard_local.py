"""One user-approved local CPU evaluation of P4447 on the existing P4448 parent.
Do a real centre similarity query with explicit local provenance first. Only
'check' contacts the centre. This cannot register a run, issue receipts, finalize
a parent, enable GPU or publish evidence. Do not use for other experiments.
"""
import argparse
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import shutil
from pathlib import Path
import time
import traceback
from datetime import datetime
import p4447_guard_plan as core
import p4449_guard_review as review
from p4443_restore import read,save,file_sha,digest,check_write,need

BASE=core.BASE/'p4450'
DEST=BASE/'pending'
PRIOR=core.BASE/'p4448'/'pending'
PARENT=PRIOR/'p4441'
PLAN=BASE/'local.plan.json'
PF=BASE/'preflight.json'
EXPECTED='e35709368fa1fe4be016b43a5cd6b0f003cc12aaf9d191e0835320132cda8509'
FROZEN='e3e4f5156a7b7b154bf39325d866e6f1d36afa1a3fa3dc1f7b0d004cd379be16'
CODE=[*core.CODE,Path(review.__file__).resolve(),Path(__file__).resolve()]
NOTE='Unregistered local CPU review only. P4440 full receipt unavailable, P4441 proofs local P4448 only. No scientific approval.'

def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def inventory(root):
    return {f.name:dict(bytes=f.stat().st_size,sha256=file_sha(f)) for f in sorted(root.iterdir())
            if f.is_file() and f.name!='local-index.json'}

def plan():
    rule=core.design()
    need(rule==read(core.FROZEN) and file_sha(core.FROZEN)==FROZEN,'P4447 drift')
    need(file_sha(PRIOR/'local-index.json')==EXPECTED,'P4448 index drift')
    parent_hash=read(PRIOR/'local-index.json')['children']['p4441']
    need(parent_hash==file_sha(PARENT/'local-index.json'),'parent index')
    refs=[dict(rule['source']),dict(plan=rule['prior_plan'],local_index_sha256=parent_hash,
                                   state='local P4448, no P4441 centre registration')]
    p=core.bound(rule,refs)
    p['title']='P4450 P4447 原冻结规则的本地复算查重（母件待验回）'
    p['analysis']['selection'].update(scope=NOTE,prior_index=EXPECTED,
        source_manifest_scope='P4440 expected full manifest only. Not finalized.',
        wrapper_sha256=file_sha(CODE[-1]),review_sha256=file_sha(CODE[-2]))
    need(core.validate_plan(p)[0]==rule['acquisition'],'unintended acquisition')
    return p

def verify_inputs(p):
    root,_,spec,meta=core.archive.inventory('p4440')
    need(root==core.SOURCE and meta==read(core.archive.OUT/'p4440-inventory.json')
         and spec==read(root/core.archive.MANIFEST),'original inventory')
    rule=read(core.FROZEN)
    need(digest(core.archive.final_for('p4440',meta))==rule['source']['manifest'],'expected manifest')
    idx=read(PARENT/'local-index.json')
    need(idx['state']=='completed' and inventory(PARENT)==idx['files'],'prior files')
    need(read(PARENT/'conclusion.json')['completed']==180 and
         file_sha(PARENT/'analysis.plan.json')==rule['prior_plan'],'prior proof count or identity')
    need(file_sha(root/'questions.json')==file_sha(PARENT/'questions.json')==p['dataset']['content_sha256'],
         'row identity')
    src=read(PARENT/'reproducibility.json')['source_hashes'][0]
    need(src['run']==meta['run'] and all(file_sha(root/k)==v for k,v in src['hashes'].items()),'source drift')
    return dict(parent_index=file_sha(PARENT/'local-index.json'),source=src,
                inventory_sha256=file_sha(core.archive.OUT/'p4440-inventory.json'))

def check(token):
    need(not PF.exists() and not DEST.exists(),'review saved check')
    p=plan()
    core.freeze(PLAN,p)
    client=core.Client(token_file=token)
    pf=client.preflight(p)
    save(PF,pf)
    print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
    for row in pf['matches']:
        if set(row['reasons'])&{'same_acquisition_key','same_analysis_key'}:
            print(row['run_id'],row['state'],row['title'],row['reasons'])

def execute(preflight_id):
    need(not DEST.exists() and not (core.OUT/'audit').exists(),'prior attempt or formal run')
    p=plan()
    pf=read(PF)
    need(p==read(PLAN) and pf['plan_sha256']==digest(p) and pf['preflight_id']==preflight_id
         and (pf['acquisition_key'],pf['analysis_key'])==core.validate_plan(p),'wrong preflight')
    need(not any('same_analysis_key' in r['reasons'] and r['state'] in ('completed','running')
                 for r in pf['matches']),'prior analysis')
    refs=verify_inputs(p)
    check_write(DEST,512*2**20)
    DEST.mkdir()
    before=core.PARENT
    start=time.monotonic()
    stamp=[-100]
    def progress(n,heartbeat=False):
        elapsed=time.monotonic()-start
        if elapsed>core.SECONDS:raise TimeoutError('1800 second limit')
        if heartbeat and elapsed-stamp[0]<30:return
        stamp[0]=elapsed
        eta=f'{elapsed*(60-n)/n:.1f}s' if n else 'pending'
        text=f'{now()} groups={n}/60 elapsed={elapsed:.1f}s ETA={eta}'
        with (DEST/'output.log').open('a',encoding='utf8') as f:print(text,file=f,flush=True)
        print(text,flush=True)
        check_write(DEST,32*2**20)
    state='failed'
    report={}
    try:
        progress(0)
        save(DEST/'reproducibility.json',dict(start=now(),source=refs,environment=core.runtime_identity(),
            plan_sha256=digest(p),preflight_sha256=file_sha(PF),preflight_id=preflight_id,
            authorization='Affirmative reply to P4449 question. Single P4447 CPU analysis only.',
            scripts={k.name:file_sha(k) for k in CODE},scope=NOTE,run_id=None))
        for k in CODE:shutil.copyfile(k,DEST/k.name)
        shutil.copyfile(PARENT/'questions.json',DEST/'questions.json')
        need(file_sha(DEST/'questions.json')==p['dataset']['content_sha256'],'questions')
        core.PARENT=PARENT
        report=core.audit(DEST,progress)
        need(report['completed']==60 and report['orientations']==800 and
             sum(report['mask_provenance'].values())==960,'missing cases')
        need(plan()==p and verify_inputs(p)==refs,'material changed')
        state='completed'
    except BaseException as err:
        if isinstance(err,(KeyboardInterrupt,TimeoutError)):state='interrupted'
        report.update(error=traceback.format_exc())
        raise
    finally:
        core.PARENT=before
        report.update(scope=NOTE,centre_registered=False,scientific_review='pending')
        save(DEST/'conclusion.json',report)
        save(DEST/'local-index.json',dict(finished=now(),state=state,files=inventory(DEST),scope=NOTE))
    print(report,flush=True)

def audit():
    ix=read(DEST/'local-index.json')
    need(ix['state']=='completed' and ix['files']==inventory(DEST),'output drift')
    meta=read(DEST/'reproducibility.json')
    need(meta['scripts']=={k.name:file_sha(k) for k in CODE} and file_sha(PLAN)==meta['plan_sha256']
         and file_sha(PF)==meta['preflight_sha256'],'protocol drift')
    report=review.verify_artifacts(DEST,PARENT,core)
    report.update(scope=NOTE,index_sha256=file_sha(DEST/'local-index.json'))
    core.freeze(BASE/'summary.json',report)
    print(report['conclusions']['joint']['overall'])
    print(report['matches'],report['unknown'],report['triad_exclusions_by_site'])

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=('check','local','audit'))
    arg.add_argument('--token-file',type=Path)
    arg.add_argument('--reviewed-preflight')
    opts=arg.parse_args()
    check_write(BASE,512*2**20)
    if opts.action=='check':check(opts.token_file)
    elif opts.action=='local':execute(opts.reviewed_preflight)
    else:audit()

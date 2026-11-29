"""Continue the original frozen crossover using its verified behavioral cohort."""
from itertools import batched
import os
from pathlib import Path
import subprocess
import sys
import time
from functools import partial
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path.insert(0,str(ROOT/'tests/gpt5'))
import b39_write_read_cross as study
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

ENTRY=ROOT/'tests/gpt5/b39_write_read_resume.py'
SOURCE=study.OUT.parent/'routine-work/run-9sogo0k2'
RECEIPT='10d33f24e60863816a4e9e778f78e94348c0d070eb31cef817438d896d95a4cf'
read=study.cross.read


def inputs():
    proof=read(SOURCE/'server-receipt.json')
    hashes={a['name']:a['sha256'] for a in proof['artifacts']}
    if proof['receipt_sha256']!=RECEIPT or not proof['readback_verified']:
        raise ValueError('Interrupted archive receipt mismatch')
    for name in ('questions.jsonl','protocol.json','case_results.jsonl','conclusion.json'):
        if hashes[name]!=file_sha(SOURCE/name):
            raise ValueError('Archived bytes differ: '+name)
    old=read(SOURCE/'protocol.json')
    summary=read(SOURCE/'conclusion.json')
    before=study.cross.lines(SOURCE/'case_results.jsonl')
    if (summary['state']!='predictions' or len(before)!=128 or not all(summary['behavior'][f]['passed'] for f in study.FRAMES)
            or any(r['effects'] or r['run_id']!=proof['run_id'] for r in before)
            or old['analysis']['selection']['source_files']!=study.versions()):
        raise ValueError('Partial archive differs from the original behavioral gate')
    return old,proof,before,summary['behavior']


def files():
    return study.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def prepare():
    old,proof,_,_=inputs()
    interrupted=read(study.OUT.parent/'routine-work/run-9yido9w8/server-receipt.json')
    if not interrupted['readback_verified'] or interrupted['receipt_sha256']!='4f1a26d3067f985294a491b07e61bce7600c69b7fa5d24eaf829784042ef71fd':
        raise ValueError('Missing readback of the Windows commit-limit failure')
    sha=file_sha(ENTRY)
    plan=old|dict(title=old['title']+'（权重逐段读）',entrypoint_sha256=sha,
        acquisition=old['acquisition']|dict(entrypoint_sha256=sha,code_sha256=digest(files()),
            repair_of=interrupted['run_id'],failed_receipt=interrupted['receipt_sha256'],partial_receipt=RECEIPT,
            checkpoint='Same BF16 weights and kernel; pread each requested tensor instead of mapping entire shards. Retain only B39 input. Eight cases per checkpoint.'),
        analysis=old['analysis']|dict(code_sha256=digest(files())))
    validate_plan(plan)
    save(study.OUT/'pread-plan.json',plan)
    print(digest(plan),flush=True)


def context():
    qfile=Path(os.environ['AI2050_TEST_QUESTIONS'])
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan,pf,review=[read(qfile.parent/n) for n in ('protocol.json','preflight.json','review.json')]
    run=review['server_run_id']
    old,proof,before,gates=inputs()
    if (not run or not pf.get('preflight_id') or pf['plan_sha256']!=digest(plan)
            or plan['analysis']['code_sha256']!=digest(files()) or plan['analysis']['selection']!=old['analysis']['selection']
            or file_sha(qfile)!=file_sha(SOURCE/'questions.jsonl') or study.parent()[0]['receipt']!=old['analysis']['selection']['receipt']):
        raise ValueError('Unregistered or changed protocol')
    qs=study.cross.lines(qfile)
    records={r['case_id']:r|dict(run_id=run,reused_behavior_run=proof['run_id']) for r in before}
    if any(q['prompt']!=records[q['case_id']]['input'] for q in qs):
        raise ValueError('Reused prompts differ')
    return work,qs,records,gates,run,plan


def worker():
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    work,qs,records,gates,run,plan=context()
    report=dict(state='predictions',run_id=run,behavior=gates,behavior_receipt=RECEIPT)
    artifacts=[dict(path='scripts.zip',role='script',retention='core')]
    def flush():
        save(work/'conclusion.json',report)
        study.source.prior.jsonl(work/'case_results.jsonl',records.values())
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=artifacts))
    flush()
    study.source.prior.checked_model_snapshot()
    # panels_for retains a block input iff layer index >= SOURCE. Only B39 is used here.
    study.source.SOURCE=39
    with GpuLease():
        from safetensors import safe_open
        with patch('safetensors.safe_open',partial(safe_open,backend='pread')):
            model=Engine()
        try:
            with model.t.no_grad():
                predictions={}
                for n,chunk in enumerate(batched(qs,8)):
                    save(work/'active-batch.json',dict(key=f'predict-{n}'))
                    cache=work/'tmp'/f'forecast-{n:02d}'
                    cache.mkdir(parents=True,exist_ok=True)
                    seal=cache/'complete.json'
                    if not seal.exists():
                        small=study.forecasts(model,chunk,cache,plan['analysis']['selection']['coefficients'],[])
                        sha={}
                        for j in range(2):
                            path=work/f'clean-{n*2+j:03d}.npz'
                            (cache/f'clean-{j:03d}.npz').replace(path)
                            sha[path.name]=file_sha(path)
                        save(seal,dict(predictions=small,sha=sha))
                    info=read(seal)
                    if set(info['predictions'])!={q['case_id'] for q in chunk}:
                        raise ValueError('Checkpoint predictions differ')
                    for name,sha in info['sha'].items():
                        if file_sha(work/name)!=sha:
                            raise ValueError('Invalid native checkpoint')
                        artifacts.append(dict(path=name,role='native_field',retention='important'))
                    predictions.update(info['predictions'])
                    flush()
                if set(predictions)!=set(records):
                    raise ValueError('Incomplete cohort forecasts')
                save(work/'forecasts.json',predictions)
                artifacts.append(dict(path='forecasts.json',role='derived',retention='important'))
                report.update(state='interventions',forecast_sha256=file_sha(work/'forecasts.json'))
                flush()
                print('Sealed all predictions',len(predictions),report['forecast_sha256'],flush=True)
                now=time.monotonic()
                with model.block(39) as layer:
                    for i,panel in enumerate(batched(qs,4)):
                        save(work/'active-batch.json',dict(key=f'write-{i}'))
                        name=study.measure(model,layer,panel,work,i,records,predictions)
                        artifacts.append(dict(path=name,role='native_field',retention='important'))
                        study.source.prior.progress('B39 read/write',i+1,32,now,model)
                        flush()
                report.update(state='completed',**study.conclude(list(records.values())))
                flush()
        finally:
            model.close()


def collect():
    work,_,_,_,run,_=context()
    with ZipFile(work/'scripts.zip','x',compression=ZIP_DEFLATED) as z:
        for path in files():
            z.write(ROOT/path,path)
    save(work/'conclusion.json',dict(state='initializing',run_id=run))
    exits={}
    while True:
        result=subprocess.run([sys.executable,'-B','-X','faulthandler','-u',str(ENTRY),'worker'])
        if result.returncode==0:
            return
        key=read(work/'active-batch.json')['key'] if (work/'active-batch.json').exists() else 'start'
        exits[key]=exits.get(key,0)+1
        save(work/'worker-exits.json',exits)
        print('worker exit',key,hex(result.returncode&0xffffffff),flush=True)
        if result.returncode&0xffffffff!=0xc0000005 or exits[key]>=3 or sum(exits.values())>=8:
            raise RuntimeError('Persistent worker failure; checkpoints preserved')


if __name__=='__main__':
    {'prepare':prepare,'collect':collect,'worker':worker}[sys.argv[1]]()

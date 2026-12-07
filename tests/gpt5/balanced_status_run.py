"""Register a CPU forecast freeze or measure the sealed balanced status pairs."""
import argparse
from collections import Counter, deque
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import balanced_status_panel as panel
from deploy.storage_policy import checked_dir, check_write
from deploy.test_archive_client import Client, runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan


prior,gate,OUT=panel.prior,panel.gate,panel.OUT
HERE=prior.ROOT/'tests/gpt5'
ENTRY=HERE/'balanced_status_run.py'
PREP='q14-role-permutation-switch-preparation-v1'
METHOD='role-permutation-switch-v1'
SECONDS=3300
PEAK=4*2**30
LIMIT=8


def put_lines(path,rows):
    gate.panel.atomic(path,b''.join(canonical(r)+b'\n' for r in rows))


def sources():
    files=[ENTRY,Path(panel.__file__),Path(prior.__file__),Path(gate.__file__),*gate.sources()]
    return {p.relative_to(prior.ROOT).as_posix():file_sha(p) for p in files}


def validated_sources(lookup):
    for source in (prior.SOURCE,panel.NEW_SOURCE):
        signed=lookup['verified'][source.name]
        for name,sha in signed['inputs'].items():
            assert file_sha(source/name)==sha
    old,new=[prior.read(s/'protocol.json')['acquisition'] for s in (prior.SOURCE,panel.NEW_SOURCE)]
    assert all(old[k]==new[k] for k in ('model_snapshot','tokenizer_sha256','precision'))
    assert file_sha(gate.panel.MODEL/'tokenizer.json')==old['tokenizer_sha256']


def preparation_plan(lookup, hashes):
    p=prior.read(prior.SOURCE/'protocol.json')
    p.update(title='配平角色换答：冻结未见家族、句式与逐题预测',
        objective='使用两个已有面板拟合冻结的先验换答规则。对未测的角色与键、色全排列生成逐题输出。',
        hypothesis='跨身份的角色相对位置能预报自然换答。',principle='旧正文交叉校准，确认题只读可见前缀。首个新模型读数之前封存全部预测。',
        alternatives='现行、照规则、词形或绝对位置可解释换答。',criteria=panel.CRITERIA,
        entrypoint_sha256=file_sha(ENTRY),execution_args=['prepare'])
    p['analysis'].update(method_version='role-permutation-switch-prep-v1',code_sha256=digest(hashes),scoring_sha256=file_sha(Path(panel.__file__)),
        selection=dict(training=lookup['verified'],no_forward=True,seed=panel.SEED,confirmation_new_families=48,
                       frames=panel.BODIES,methods=panel.METHODS,criteria=panel.CRITERIA))
    validate_plan(p)
    return p


def future_plan(qs,hashes,thresholds):
    p=prior.read(prior.SOURCE/'protocol.json')
    qsha=file_sha(OUT/'questions.jsonl')
    p.update(title='颜色、标签与角色配平：自然换答前瞻确认',objective='预测同一前缀只改状态时何时实际改变完整色名，并区分按规则换色和其他换色。',
        hypothesis='旧面板学到的角色寻址相对次序在新物件与两种新正文上能区分改变和保持。',
        principle='相同快照，成对单 token 替换，完整自然贪心输出及全词表逐生成步复核。按题与按家族分别评分。',
        alternatives='位置、真实色词偏好、指令遵循和格式错误。',criteria=panel.CRITERIA,entrypoint_sha256=file_sha(ENTRY),execution_args=['measure'])
    p['family_ids']=sorted({q['family'] for q in qs})
    p['dataset'].update(id='balanced-role-status-'+qsha[:16],revision='v1',case_count=len(qs),questions_file_sha256=qsha,
        content_sha256=digest([q['input_sha256'] for q in qs]),split_manifest_sha256=digest([[q['family'],q['frame'],q['instruction']] for q in qs]),
        exposure='S1–S4 与结果已暴露，仅用于发现和校准。48 个新物件家族、两套新正文章法和两种新指令在私有确认侧封存。')
    p['acquisition'].update(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=qsha,entrypoint_sha256=file_sha(ENTRY),
        environment_sha256=digest(runtime_identity()),seed=panel.SEED,code_sha256=digest(hashes))
    p['acquisition']['generation'].update(script_args=['measure'],layer_major_cohort=96,max_new_tokens=LIMIT)
    p['acquisition']['capture']=dict(boundary='First B39 G/H/U/A at last prompt position, native BF16 full logits at each genuinely emitted step including EOS.',
        layers=[39],readouts=['last_prompt_token','each_live_greedy_step'],targets=['B39/U16269'])
    p['analysis'].update(method_version=METHOD,code_sha256=digest(hashes),scoring_sha256=file_sha(Path(panel.__file__)),
        required_artifact_roles=['questions','protocol','script','case_results','results','log','reproducibility','native_field'],
        selection=dict(preparation=PREP,forecast_sha256=file_sha(OUT/'predictions.private.jsonl'),source_hashes=hashes,
                       operating_points=thresholds,methods=panel.METHODS,bootstrap_family_draws=4000,
                       max_gpu_seconds=SECONDS,max_new_tokens=LIMIT,disk_budget_bytes=PEAK,
                       power='per frame: >=24 pairs and >=12 distinct families in each actual class; cluster bootstrap paired over families',
                       primary='Different complete valid colors under on/off. Conditional accuracy excludes unclassifiable pairs; all rows enter exact accuracy.',
                       negative_controls=['current','rule','lexical','position'],intervention=False))
    validate_plan(p)
    return p


def prepare(client):
    checked_dir(OUT,50*2**20)
    lookup=prior.read(OUT/'lookup.json')
    validated_sources(lookup)
    for signed in lookup['verified'].values():
        rec=client.request('/runs/'+signed['run']+'/receipt?verify=true')
        assert rec['readback_verified'] and rec['receipt_sha256']==signed['receipt']
    if (OUT/'server-receipt.json').is_file():
        rec=client.request('/runs/'+PREP+'/receipt?verify=true')
        assert rec['readback_verified'] and rec['receipt_sha256']==prior.read(OUT/'server-receipt.json')['receipt_sha256']
        assert prior.read(OUT/'conclusion.json')['state']=='proposed'
        print('existing verified freeze',rec['receipt_sha256'])
        return
    hashes=sources()
    plan=preparation_plan(lookup,hashes)
    pre=prior.read(OUT/'preflight.json') if (OUT/'preflight.json').exists() else client.preflight(plan)
    assert pre['plan_sha256']==digest(plan)
    save(OUT/'preflight.json',pre)
    if not (OUT/'registration.json').exists():
        assert not any('same_analysis_key' in m['reasons'] for m in pre['matches'])
        reg=client.start(pre,PREP,'analysis_only','复用旧面板训练并封存正交配平新题的答案对预测和操作阈值。',prior.PARENT)
        save(OUT/'registration.json',reg)
    assert prior.read(OUT/'registration.json')['plan_sha']==digest(plan)
    save(OUT/'protocol.json',plan)
    roles={'protocol.json':'protocol','questions.jsonl':'questions','predictions.private.jsonl':'case_results','reproducibility.json':'reproducibility',
           'proposal.json':'protocol','proposal-preflight.json':'reproducibility','balance.json':'derived','conclusion.json':'results','worker.log':'log',
           'lookup.json':'reproducibility'}
    for name in hashes:
        path=prior.ROOT/name
        shutil.copyfile(path,OUT/path.name)
        roles[path.name]='script'
    try:
        qs,audit=panel.material(prior.read(prior.SOURCE/'freeze.json'))
        put_lines(OUT/'questions.jsonl',qs)
        save(OUT/'balance.json',audit)
        bank,thresholds=panel.fit()
        predicted=panel.forecast(qs,bank,thresholds)
        put_lines(OUT/'predictions.private.jsonl',predicted)
        plan=future_plan(qs,hashes,thresholds)
        save(OUT/'proposal.json',plan)
        check=client.preflight(plan)
        save(OUT/'proposal-preflight.json',check)
        assert not any('same_acquisition_key' in m['reasons'] for m in check['matches'])
        forecast_counts={f:{m:sum(r['methods'][m]['switch'] for r in predicted if r['status']=='失效' and r['frame']==f)
                            for m in panel.METHODS} for f in panel.BODIES}
        report=dict(state='proposed',rows=len(qs),pairs=len(qs)//2,families=audit['families'],freeze_sha256=digest(plan),
                    forecast_sha256=file_sha(OUT/'predictions.private.jsonl'),operating_points=thresholds,
                    predicted_switch_counts=forecast_counts,training_pairs=len(bank),gpu_started=False,private=True)
        status='completed'
    except (Exception,KeyboardInterrupt) as exc:
        status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
        report=dict(state=status,error=type(exc).__name__+': '+str(exc),gpu_started=False)
    save(OUT/'conclusion.json',report)
    save(OUT/'reproducibility.json',dict(inputs=lookup['verified'],sources=hashes,seed=panel.SEED,numpy=np.__version__,
        git_sha=prior.git_value('rev-parse','HEAD'),runtime=runtime_identity(),command='balanced_status_run.py replay'))
    (OUT/'worker.log').write_text(json.dumps(report,ensure_ascii=False)+'\n',encoding='utf-8')
    save(OUT/'artifacts.json',dict(schema='research_test_files.v1',files=[
        dict(path=n,role=r,retention='core') for n,r in roles.items() if (OUT/n).is_file()]))
    receipt=client.submit(PREP,OUT/'artifacts.json',status,json.dumps(report,ensure_ascii=False))
    assert receipt['readback_verified'] and not receipt['missing_core_roles'] and status=='completed',report
    print('sealed',receipt['receipt_sha256'],report,flush=True)


def check_seal(qpath):
    proof=prior.read(OUT/'server-receipt.json')
    files={a['name']:a['sha256'] for a in proof['artifacts']}
    assert proof['readback_verified'] and proof['run_id']==PREP
    for name in ('proposal.json','questions.jsonl','predictions.private.jsonl','balance.json','conclusion.json'):
        assert file_sha(OUT/name)==files[name]
    p=prior.read(OUT/'proposal.json')
    assert digest(p)==prior.read(OUT/'conclusion.json')['freeze_sha256']
    assert p['analysis']['selection']['source_hashes']==sources() and file_sha(qpath)==files['questions.jsonl']
    return p,proof


def first_bits(values):
    bits=values.view(np.uint32)
    if values.dtype!=np.float32 or np.any(bits & 65535):
        raise ValueError('first-step logits not exact BF16')
    return (bits>>16).astype('<u2')


def verify_arrays(work,records,files,answers):
    import io
    by_file={}
    for r in records:
        by_file.setdefault(r['vocab_file'],[]).append(r)
    assert set(by_file)==set(files)
    for name,subset in by_file.items():
        with ZipFile(work/name) as archive:
            assert len(archive.namelist())==len(subset)
            for r in subset:
                data=np.load(io.BytesIO(archive.read(r['case_id']+'.npy')),allow_pickle=False)
                logits=(data.astype(np.uint32)<<16).view(np.float32)
                assert data.dtype==np.dtype('<u2') and logits.shape==(len(r['tokens']),r['vocab_width'])
                assert np.isfinite(logits).all() and logits.argmax(1).tolist()==r['tokens']
                assert r['ended']==(r['tokens'][-1] in gate.panel.EOS)
                assert gate.scoring.vocab(logits[0],answers)==r['color_scores']


def acquire(work,qs,marker,publish):
    import io
    import torch
    from kv_bf_q14 import Engine
    from c022_bounded_bf16_reader import bounded_engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot
    from time import monotonic
    start=last=monotonic()
    done=0
    metrics=[]
    rows,files=[],[]
    print(f'checking snapshot 0/{len(qs)}, max_seconds={SECONDS}',flush=True)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and snapshot(gate.panel.MODEL)==marker['model_snapshot']
    def heartbeat(force=False):
        nonlocal last
        now=monotonic()
        if now-start>SECONDS:
            raise TimeoutError('GPU measurement exceeded frozen budget')
        if force or now-last>=45:
            shared=gate.old_runner.shared_memory()
            elapsed=now-start
            stat=dict(done=done,total=len(qs),elapsed_seconds=round(elapsed,1),
                      eta_seconds=round(elapsed*(len(qs)-done)/done,1) if done else None,
                      cuda_peak_bytes=torch.cuda.max_memory_allocated(),wddm_shared_bytes=shared)
            metrics.append(stat)
            print(json.dumps(stat),flush=True)
            last=now
    with GpuLease(),torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        engine=bounded_engine(Engine)()
        try:
            heartbeat(True)
            for offset in range(0,len(qs),96):
                check_write(work,300*2**20,operation='逐生成步 BF16 词表与同题证据')
                packs=[gate.forward.prepare(engine,qs[i:i+4]) for i in range(offset,min(offset+96,len(qs)),4)]
                gate.forward.cohort_forward(engine,packs,heartbeat)
                for pack in packs:
                    first=first_bits(pack['fields']['logits_clean'])
                    pack['steps']=[[v] for v in first]
                current=deque()
                original=engine.logits
                def keep_logits(h):
                    if not current:
                        current.extend(p for p in packs if any(p['alive']))
                    pack=current.popleft()
                    tensor=original(h)
                    assert tensor.dtype==torch.bfloat16
                    bits=tensor.contiguous().view(torch.uint16).cpu().numpy()
                    for j,alive in enumerate(pack['alive']):
                        if alive:
                            pack['steps'][j].append(bits[j])
                    return tensor
                with patch.object(engine,'logits',keep_logits):
                    gate.forward.cohort_greedy(engine,packs,heartbeat)
                assert not current
                name=f'vocab-{offset:04d}.zip'
                cohort=[]
                with ZipFile(work/(name+'.partial'),'w',compression=ZIP_DEFLATED,compresslevel=2) as dest:
                    for pack in packs:
                        for j,q in enumerate(pack['rows']):
                            tokens=pack['emitted'][j]
                            values=np.stack(pack['steps'][j]).astype('<u2',copy=False)
                            assert len(values)==len(tokens) and ((values.astype(np.uint32)<<16).view(np.float32).argmax(1).tolist()==tokens)
                            stream=io.BytesIO()
                            np.save(stream,values,allow_pickle=False)
                            dest.writestr(q['case_id']+'.npy',stream.getvalue())
                            actual=engine.tok.decode(tokens,skip_special_tokens=True).strip()
                            ended=not pack['alive'][j]
                            row={k:q[k] for k in ('case_id','family','pair_id','input_sha256','frame','instruction','role_colors','role_keys','status','gold')}
                            row.update(zip(('G','H','U','A'),pack['fields']['native_g_h_u_a'][j].tolist(),strict=True))
                            cohort.append(dict(row,tokens=tokens,answer=actual,ended=ended,first_token=tokens[0],
                                correct=ended and actual in (q['gold'],q['gold']+'色'),vocab_file=name,vocab_width=values.shape[1],
                                color_scores=gate.scoring.vocab(pack['fields']['logits_clean'][j],marker['answers'])))
                (work/(name+'.partial')).replace(work/name)
                files.append(name)
                rows.extend(cohort)
                put_lines(work/'case_results.jsonl',rows)
                publish(files)
                done=len(rows)
                heartbeat(True)
                del packs,pack,cohort
        finally:
            engine.close()
    return rows,files,metrics


def measure():
    work=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),PEAK)
    qfile=Path(os.environ['AI2050_TEST_QUESTIONS'])
    p,proof=check_seal(qfile)
    approval=prior.read(OUT/'approval.json')
    assert approval['approved'] and approval['plan_sha256']==digest(p) and approval['freeze_receipt']==proof['receipt_sha256']
    assert file_sha(Path(__file__))==p['entrypoint_sha256']
    qs=prior.lines(qfile)
    pred=prior.lines(OUT/'predictions.private.jsonl')
    assert len(qs)==len(pred)==864 and all(q['input_sha256']==v['input_sha256'] and q['case_id']==v['case_id'] for q,v in zip(qs,pred,strict=True))
    marker=prior.read(prior.SOURCE/'freeze.json')
    assert marker['model_snapshot']==p['acquisition']['model_snapshot']
    assert file_sha(gate.panel.MODEL/'tokenizer.json')==p['acquisition']['tokenizer_sha256']==marker['tokenizer_sha256']
    extras={'predictions.private.jsonl':'derived','balance.json':'derived','approval.json':'reproducibility','freeze-receipt.json':'reproducibility'}
    for name in extras:
        shutil.copyfile(OUT/('server-receipt.json' if name=='freeze-receipt.json' else name),work/name)
    def publish(files):
        roles={**extras,**{n:'native_field' for n in files}}
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,
             retention='important' if r=='native_field' else 'core') for n,r in roles.items() if (work/n).is_file()]))
    publish([])
    try:
        rows,files,resources=acquire(work,qs,marker,publish)
        verify_arrays(work,rows,files,marker['answers'])
        pairs,summary=panel.score(qs,rows,pred)
        put_lines(work/'paired-scores.jsonl',pairs)
        save(work/'resource-readings.json',resources)
        extras.update({'paired-scores.jsonl':'derived','resource-readings.json':'reproducibility'})
        publish(files)
        summary.update(freeze_receipt=proof['receipt_sha256'],forecast_sha256=file_sha(work/'predictions.private.jsonl'),
                       rows=len(rows),pairs=len(pairs),complete_vocab_steps=sum(len(r['tokens']) for r in rows),native_dtype='BF16',
                       vocab_archives=len(files),no_intervention=True)
        save(work/'conclusion.json',summary)
    except (Exception,KeyboardInterrupt) as exc:
        (work/'case_results.jsonl').touch()
        save(work/'conclusion.json',dict(completed=False,rows=len(prior.lines(work/'case_results.jsonl')),error=type(exc).__name__+': '+str(exc)))
        raise


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','replay','measure'))
    cli.add_argument('--token-file',type=Path)
    args=cli.parse_args()
    if args.action=='prepare':
        prepare(Client(token_file=args.token_file))
    elif args.action=='replay':
        p,_=check_seal(OUT/'questions.jsonl')
        validated_sources(prior.read(OUT/'lookup.json'))
        qs,audit=panel.material(prior.read(prior.SOURCE/'freeze.json'))
        bank,thresholds=panel.fit()
        assert qs==prior.lines(OUT/'questions.jsonl') and audit==prior.read(OUT/'balance.json')
        assert panel.forecast(qs,bank,thresholds)==prior.lines(OUT/'predictions.private.jsonl')
        assert thresholds==p['analysis']['selection']['operating_points']
        print('exact replay of 864 questions, 432 pairs and 4320 forecasts')
    else:
        measure()

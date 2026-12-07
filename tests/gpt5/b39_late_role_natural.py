"""Acquire and score only the frozen B39/U16269 late-role natural panel."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile

import numpy as np

import b39_late_role_materials as material
import b39_role_confirm as forward
import b39_role_execute as execution
import b39_role_native as native
import b39_role_panel as panel
import b39_role_score as scoring
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest


ROOT = material.OUT
WORK = ROOT / 'capture'
ARCHIVE = ROOT / 'natural'
COHORT = 96
LIMIT = 5400
N_BOOT = 20000
BOOT_SEED = 1626911
GATES = {'G': .5, 'U': .5, 'M': .25}
FIELDS = ('G','H','U','A','M','green_over_blue','green_over_yellow')
PARENT = 'q14-16269-roles-f16be295-dose-v2-role-diagnostic-v1'


def prepared():
    marker = panel.read(ROOT/'freeze.json')
    for name, expected in marker['artifacts'].items():
        if panel.file_sha(ROOT/name) != expected:
            raise ValueError('frozen materials changed')
    if (marker['tokenizer_sha256'] != panel.file_sha(panel.MODEL/'tokenizer.json')
            or panel.file_sha(material.DESIGN) != marker['prereg_sha256']
            or panel.file_sha(Path(material.__file__)) != marker['source_sha256']):
        raise ValueError('frozen tokenizer, builder or protocol changed')
    return marker, panel.lines(ROOT/'questions.jsonl'), panel.file_sha(ROOT/'freeze.json')


def registration(client, rows, freeze, marker):
    own = Path(__file__)
    files = [own, Path(material.__file__), material.DESIGN, Path(forward.__file__),
             Path(execution.__file__), Path(native.__file__), Path(panel.__file__), Path(scoring.__file__),
             panel.HERE/'c022_bounded_bf16_reader.py', panel.ROOT/'tests/glm5/kv_bf_q14.py']
    hashes = {str(f.relative_to(panel.ROOT)): panel.file_sha(f) for f in files}
    runtime = runtime_identity()
    families = ['b39-role-event-'+digest([r['obj']])[:24] for r in panel.read(ROOT/'families.json')]
    selection = dict(freeze_sha256=freeze, parent=PARENT, bootstrap_draws=N_BOOT, bootstrap_seed=BOOT_SEED,
                     family_strata=['frame','mirrored_id'], primary_contrasts=['E','first_minus_last',
                     'N_minus_E','C_minus_N'], meaningful_thresholds=GATES, multiplicity=12,
                     each_cell_each_frame_accuracy=.90, joint_withdrawal_family_accuracy=.80)
    plan = dict(schema='research_test_plan.v1', kind='real', domains=['KN','RS'], family_ids=families,
                title='B39/U16269 固定正文的后置身份与行位 · 自然前向',
                objective='拆分蓝字、首末行和作废/示例/备选的影响，先校验撤回任务。',
                principle='配对色 token、配平行位、末尾身份指针随机因素，真实 BF16 自然 G/H/U/A 与词表。',
                hypothesis='同一颜色输入可经物理行位或末尾身份决定其可测强度。',
                alternatives='位置或相邻结构、一般颜色词效应、晚出现的有效性约束及弱候选分数。',
                criteria='按冻结协议同时区间、同时行为门和逐题结果；无屏蔽、无恢复、无原锁箱。',
                dataset=dict(id='b39-u16269-late-role-'+freeze[:8], revision='natural-v1',
                             content_sha256=digest([r['input_sha256'] for r in rows]),
                             split_manifest_sha256=digest(families), case_count=len(rows),
                             exposure='新设计自然诊断；材料和评分先冻结；原锁箱未使用'),
                acquisition=dict(model_id='Qwen3-14B', model_snapshot=marker['model_snapshot'],
                                 tokenizer_sha256=marker['tokenizer_sha256'], inputs_sha256=digest([r['input_ids'] for r in rows]),
                                 code_sha256=digest(hashes), environment_sha256=digest(runtime),
                                 precision='native BF16 CUDA + CPU bounded pread', seed=material.SEED,
                                 generation=dict(do_sample=False, thinking=False, max_new_tokens=8,
                                                 batch=4, fixed_width=panel.PAD, layer_major_cohort=COHORT,
                                                 eos=list(panel.EOS)),
                                 capture=dict(layers=[39],readouts=['last_prompt_token'],targets=['B39/U16269'],
                                              boundary='native G/H/U/A, B39 residual before final normalization and logits')),
                analysis=dict(method_version='b39-u16269-late-role-natural-v1', code_sha256=digest(hashes),
                              scoring_sha256=panel.file_sha(own), selection=selection,
                              required_artifact_roles=[*execution.CORE,'native_field']))
    run_id = 'q14-u16269-late-role-'+freeze[:8]+'-natural-v1'
    reg_path = ARCHIVE/'registration.json'
    if reg_path.exists():
        current = client.request('/runs/'+run_id)
        if panel.read(ARCHIVE/'protocol.json') != plan or current['plan_sha'] != digest(plan):
            raise ValueError('code, environment or inputs differ from the registered run')
        if current['state'] != 'running':
            raise ValueError('run already closed; inspect or verify the receipt')
        return run_id

    ARCHIVE.mkdir(exist_ok=True)
    for f in [*files, ROOT/'questions.jsonl', ROOT/'freeze.json', ROOT/'families.json', ROOT/'material_audit.json']:
        shutil.copyfile(f, ARCHIVE/f.name)
    save(ARCHIVE/'protocol.json',plan)
    old = client.request('/runs/'+PARENT+'/receipt?verify=true')
    if not old['readback_verified']:
        raise ValueError('parent case results did not verify')
    checked = client.preflight(plan)
    save(ARCHIVE/'preflight.json',checked)
    if any({'same_acquisition_key','same_analysis_key'}.intersection(m['reasons']) for m in checked['matches']):
        raise ValueError('another run has this acquisition or analysis; do not duplicate it')
    started = client.start(checked,run_id,'new_acquisition',
                           '原自然题的角色随正文措辞变化。需要新题正交互换末尾指针、行位和词色，加示例与撤回；仅做自然前向。',PARENT)
    if started['id'] != run_id or started['plan_sha'] != digest(plan) or started['state'] != 'running':
        raise ValueError('registered plan or state differs')
    save(reg_path,started)
    save(ARCHIVE/'reproducibility.json', dict(sources=hashes,runtime=runtime,freeze_sha256=freeze,
                                            parent_receipt=old['receipt_sha256'],approval='explicit natural-only user request'))
    print(f'{run_id} registered, preflight {checked["preflight_id"]}, {len(checked["matches"])} matches',flush=True)
    return run_id


def shared_memory():
    """Report WDDM shared GPU bytes for the Python worker when the counter is available."""
    pid = os.getpid()
    command = ("$ErrorActionPreference='Stop'; "
               "$all=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory; "
               f"$all | Where-Object {{ $_.Name -like 'pid_{pid}_*' }} | "
               "Measure-Object -Property SharedUsage -Sum | Select-Object -ExpandProperty Sum")
    try:
        r = subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',command],
                           capture_output=True,text=True,timeout=3,creationflags=subprocess.CREATE_NO_WINDOW)
        return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else None
    except (OSError,subprocess.TimeoutExpired):
        return None


def completed_chunks():
    chunks = {}
    for file in sorted(WORK.glob('natural-*.sha.json')):
        rec = panel.read(file)
        stem = WORK/f'natural-{rec["index"]:04d}'
        if (panel.file_sha(stem.with_suffix('.json'))!=rec['records']
                or panel.file_sha(stem.with_suffix('.npz'))!=rec['scores']):
            raise ValueError('committed shard altered')
        chunks[rec['index']] = rec
    return chunks


def capture(rows,freeze,run_id):
    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.natural_register_runner import snapshot

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or snapshot(panel.MODEL)!=panel.SNAPSHOT:
        raise RuntimeError('frozen CUDA BF16 snapshot unavailable')
    WORK.mkdir(exist_ok=True)
    binding = dict(freeze_sha256=freeze,server_run_id=run_id,stage='natural',split='late-role')
    marker = WORK/'binding.json'
    if marker.exists() and panel.read(marker)!=binding:
        raise ValueError('checkpoint belongs to a different registered run')
    save(marker,binding)
    chunks = completed_chunks()
    started = time.monotonic()
    evaluated = len(chunks)*native.BATCH
    shared_samples = []
    empty_forecasts = {r['case_id']:{} for r in rows}
    with torch.inference_mode(), execution.timed(ARCHIVE/'worker.log',LIMIT) as (clock,emit):
        emit(f'natural {evaluated}/{len(rows)} loading model; shared bytes pending')
        torch.cuda.reset_peak_memory_stats()
        engine = bounded_engine(Engine)()
        try:
            for start in range(0,len(rows),COHORT):
                clock()
                panel.check_write(WORK,100*2**20,operation='U16269 新面板自然分片')
                items = []
                for offset in range(start,min(start+COHORT,len(rows)),native.BATCH):
                    i = offset//native.BATCH
                    if i not in chunks:
                        items.append((i,forward.prepare(engine,rows[offset:offset+native.BATCH])))
                if items:
                    packs = [data for _,data in items]
                    forward.cohort_forward(engine,packs,clock)
                    forward.cohort_greedy(engine,packs,clock)
                    for i,data in items:
                        chunks[i] = forward.save_pack(WORK,engine,i,data,empty_forecasts)
                n = len(chunks)*native.BATCH
                elapsed = time.monotonic()-started
                eta = elapsed*(len(rows)-n)/max(1,n-evaluated)
                shared = shared_memory()
                shared_samples.append(shared)
                emit(f'natural {n}/{len(rows)} ETA={eta:.1f}s '
                     f'cuda_allocated={torch.cuda.memory_allocated()} cuda_peak={torch.cuda.max_memory_allocated()} '
                     f'wddm_shared={shared if shared is not None else "unavailable"}')
                del items
                if 'packs' in locals():
                    del packs
        finally:
            engine.close()
    if list(sorted(chunks)) != list(range(len(rows)//native.BATCH)):
        raise ValueError('acquisition did not complete all batches')
    cpu_gpu = dict(seconds=time.monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                   sampled_wddm_shared_bytes=shared_samples)
    save(WORK/'natural-done.json',binding | {'chunks':[chunks[i] for i in sorted(chunks)],'resources':cpu_gpu})


def package(marker,rows):
    expected = {r['case_id']:r for r in rows}
    output = {}
    batches = list(completed_chunks().values())
    for start in range(0,len(batches),16):
        zip_path = ARCHIVE/f'late-native-{start//16:02d}.zip'
        with ZipFile(zip_path,'w',compression=ZIP_STORED) as bundle:
            for batch in batches[start:start+16]:
                stem = WORK/f'natural-{batch["index"]:04d}'
                paths = [stem.with_suffix(ext) for ext in ('.json','.npz','.sha.json')]
                for file in paths:
                    bundle.write(file,arcname=file.name)
                with np.load(paths[1],allow_pickle=False) as raw:
                    entries, logits, states = panel.read(paths[0]), raw['logits_clean'], raw['native_g_h_u_a']
                    for rec,vector,state in zip(entries,logits,states,strict=True):
                        key = rec['case_id']
                        q = expected[key]
                        if (key in output or rec['input_sha256'] != q['input_sha256']
                                or [rec[k] for k in FIELDS[:4]] != state.tolist()):
                            raise ValueError(f'acquired case identity or activations inconsistent: {key}')
                        words = scoring.vocab(vector,marker['answers'])
                        rec.pop('forecast')
                        output[key] = rec | dict(
                            M=words['蓝']-words['黄'], green_over_blue=words['绿']-words['蓝'],
                            green_over_yellow=words['绿']-words['黄'], label_margin=scoring.gold_margin(words,q['gold']),
                            correct=bool(rec['ended'] and rec['answer'].strip() in (q['gold'],q['gold']+'色')),
                            task=q['task'],status=q['status'],position=q['position'],color=q['color'],
                            family=q['family'],frame=q['frame'],mirror=q['mirror'],first_token=int(vector.argmax()),
                            capture_bundle=zip_path.name,capture_shard=paths[1].name)
    panel.atomic(ARCHIVE/'case_results.jsonl',b''.join(panel.canonical(output[q['case_id']]) for q in rows if q['case_id'] in output))
    return output


def score(rows,output):
    family = sorted({q['family']:q for q in rows}.values(),key=lambda q:q['family'])
    cut = {frame:[i for i,q in enumerate(family) if q['frame']==frame] for frame in material.FRAMES}
    by_family = {(r['family'],r['task'],r['status'],r['position'],r['color']):r for r in output.values()}
    levels = {}
    behavior = {}
    for cell in material.CELLS:
        group = [by_family[q['family'],*cell] for q in family]
        levels[cell] = np.asarray([[r[k] for k in FIELDS] for r in group])
        behavior['-'.join(cell)] = {
            frame:dict(n=len(idx),correct=sum(group[i]['correct'] for i in idx),
                       answers=dict(Counter(group[i]['answer'].strip() for i in idx))) for frame,idx in cut.items()}
    withdraw_joint = sum(all(by_family[q['family'],*c]['correct'] for c in material.CELLS if c[0]=='withdraw') for q in family)
    behavior_pass = (withdraw_joint/len(family)>=.80 and
                     all(s['correct']/s['n']>=.90 for cell in behavior.values() for s in cell.values()))
    effects = {(status,pos): levels['live',status,pos,'蓝']-levels['live',status,pos,'黄']
               for status,pos in product('CNE',('first','last'))}
    marginal = {status: (effects[status,'first']+effects[status,'last'])/2 for status in 'CNE'}
    main = {'E':marginal['E'],
            'first_minus_last':np.mean([effects[r,'first']-effects[r,'last'] for r in 'CNE'],axis=0),
            'N_minus_E':marginal['N']-marginal['E'], 'C_minus_N':marginal['C']-marginal['N']}
    rng = np.random.default_rng(BOOT_SEED)
    strata = [[i for i,q in enumerate(family) if q['frame']==f and q['mirror']==m]
              for f,m in product(material.FRAMES,'甲乙')]
    draws = np.concatenate([rng.choice(s,size=(N_BOOT,len(s))) for s in strata],axis=1)
    primary = {}
    for name, delta in main.items():
        primary[name] = {}
        for metric, bound in GATES.items():
            v = delta[:,FIELDS.index(metric)]
            lo,hi = np.quantile(v[draws].mean(axis=1),[.025/12,1-.025/12]).tolist()
            state = 'positive' if lo>bound else 'negative' if hi<-bound else 'equivalent' if lo>=-bound and hi<=bound else 'undecided'
            primary[name][metric] = dict(mean=float(v.mean()),ci_simultaneous=[lo,hi],status=state,
                                         threshold=bound, positive_families=int((v>0).sum()))

    def describe(delta):
        return {k:dict(mean=float(delta[:,j].mean()),ci95=np.quantile(delta[:,j][draws].mean(1),[.025,.975]).tolist(),
                       frame_means={f:float(delta[indices,j].mean()) for f,indices in cut.items()})
                for j,k in enumerate(FIELDS)}

    pair_details = []
    for (status,pos), delta in effects.items():
        for q,vec in zip(family,delta,strict=True):
            minus,plus=(by_family[q['family'],'live',status,pos,c] for c in '黄蓝')
            pair_details.append(dict(family=q['family'],frame=q['frame'],mirror=q['mirror'],status=status,position=pos,
                                     minus=minus['case_id'],plus=plus['case_id'],delta=dict(zip(FIELDS,vec.tolist(),strict=True))))
    panel.atomic(ARCHIVE/'color_pairs.jsonl',b''.join(panel.canonical(r) for r in pair_details))
    return dict(behavior=behavior,behavior_gate_passed=behavior_pass,withdrawal_4_correct=withdraw_joint,
                correct_total=sum(r['correct'] for r in output.values()),primary=primary,
                color_by_cell={f'{r}-{p}':describe(d) for (r,p),d in effects.items()},
                posthoc_ineligible_if_behavior_failed=not behavior_pass,
                status_at_same_line={f'{name}-{p}':describe(effects[a,p]-effects[b,p])
                                     for name,a,b in [('C_minus_N','C','N'),('N_minus_E','N','E')]
                                     for p in ('first','last')})


@contextmanager
def attempt_lease(path, resource):
    lease = GpuLease(path)
    try:
        lease.acquire()
    except RuntimeError as exc:
        # Attempt records live outside the directory submitted as the run's archive.
        save(ROOT/'attempts'/f'{uuid4().hex}.json',
             dict(state='busy', resource=resource, pid=os.getpid(), timestamp=time.time()))
        raise RuntimeError(f'{resource} is busy; retry the attempt later') from exc
    try:
        yield
    finally:
        lease.release()


def run(archive_only=False):
    panel.check_write(ROOT, 4096, operation='自然实验运行锁')
    with attempt_lease(ROOT/'natural-run.lock', 'run'):
        run_owned(archive_only)


def run_owned(archive_only):
    marker, rows, freeze = prepared()
    panel.check_write(ARCHIVE,3*2**30,operation='U16269 新面板前向与归档')
    client = execution.connection()
    if archive_only:
        run_id = panel.read(ARCHIVE/'registration.json')['id']
        result = panel.read(ARCHIVE/'conclusion.json')
    else:
        needs_capture = not (WORK/'natural-done.json').exists()
        with attempt_lease(None, 'gpu') if needs_capture else nullcontext():
            run_id = registration(client,rows,freeze,marker)
            try:
                if needs_capture:
                    capture(rows,freeze,run_id)
                output = package(marker,rows)
                if len(output)!=len(rows):
                    raise ValueError('natural coverage did not reach 100%')
                result = score(rows,output) | dict(executed_to_completion=True, cases=len(rows),families=64,
                         resources=panel.read(WORK/'natural-done.json')['resources'])
            except (Exception,KeyboardInterrupt) as exc:
                result = dict(executed_to_completion=False,error=type(exc).__name__+': '+str(exc),
                              cases=len(package(marker,rows)))
                with (ARCHIVE/'worker.log').open('a',encoding='utf-8') as f:
                    f.write(result['error']+'\n')
        result |= dict(freeze_sha256=freeze,old_lockbox_access=False,native_intervention=False)
        save(ARCHIVE/'conclusion.json',result)
    status = 'completed' if result['executed_to_completion'] else 'failed'
    execution.receipt(client,ARCHIVE,run_id,status,{k:result.get(k) for k in
                      ('cases','families','behavior_gate_passed','old_lockbox_access','error')})
    print({k:result.get(k) for k in ('executed_to_completion','cases','correct_total','behavior_gate_passed','error')},flush=True)
    if not result['executed_to_completion']:
        raise SystemExit(1)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-only',action='store_true')
    run(parser.parse_args().archive_only)

"""Register, calibrate, execute and archive the frozen U16269 confirmation only."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
import io
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import urlencode

import numpy as np

import b39_role_native as native
import b39_role_panel as panel
import b39_role_score as scorer
from deploy.test_archive_client import Client, runtime_identity, save
from shared.dist_protocol.test_archive import digest, validate_plan

HERE = Path(__file__).resolve().parent
BASE = panel.OUT / 'registered-execution-v1'
PARENT = 'routine-run-xo7oqc02-1795697167280519400'
EXPID = 'q14-16269-roles-f16be295'
TOKEN_FILE = Path('D:/AI2050/ai2050-center-auth/admin_token')
CAL_PAD = 736
LIMITS = {'calibration': 900, 'natural': 5400, 'native': 10800}
CORE = ('protocol', 'questions', 'script', 'case_results', 'results', 'reproducibility', 'log')


def old_panel():
    source = panel.lines(panel.OLD_QUESTIONS)
    bins = defaultdict(list)
    for row in source:
        key = (row['length'], row['early'])
        if row['family_id'] not in bins[key]:
            bins[key].append(row['family_id'])
    result = []
    for key, families in sorted(bins.items()):
        for i, family in enumerate(sorted(families)[:2]):
            frame = ('station', 'form')[i]
            block = [q for q in source if q['family_id'] == family and q['frame'] == frame]
            if len(block) != 4:
                raise ValueError('calibration family does not contain all four archived cells')
            for row in sorted(block, key=lambda q: (q['palette'], q['arm'])):
                ids = row['token']['ids']
                if row['token']['read'] != len(ids)-1 or len(ids) >= CAL_PAD:
                    raise ValueError('archived coordinates inconsistent')
                result.append(dict(case_id=row['case_id'], family=row['family_id'], frame=frame, split='open-old',
                                   case=str(row['expected'])+next(c for c in row['palette'] if c != row['expected']),
                                   gold=row['expected'], input_ids=ids, text=row['input'],
                                   input_sha256=panel.sha(panel.canonical(ids)),
                                   stratum=f'{key[0]}:{key[1]}', parent=PARENT))
    if len(result) != 32:
        raise ValueError('old calibration must have eight families of four cases')
    return result


def plan_for(stage, rows, files, calibration_digest=None):
    mat = panel.verified_manifest()
    identity = panel.file_sha(panel.OUT/'freeze.json')
    scores = panel.file_sha(HERE/'b39_role_score.py')
    source = {str(p.relative_to(panel.ROOT)): panel.file_sha(p) for p in files}
    runtime = runtime_identity()
    families = sorted({row['family'] for row in rows})
    # Namespaced case-family hashes prevent falling back to bare c000 identifiers.
    domain_families = families if stage == 'calibration' else [
        'b39-role-event-'+digest(sorted({row['obj'] for row in rows if row['family'] == family}))[:24]
        for family in families]
    old = stage == 'calibration'
    design = dict(
        schema='research_test_plan.v1', kind='real',
        title='B39/U16269 蓝色角色 · '+{'calibration':'开放旧题 CUDA 技术校准',
                                   'natural':'冻结确认自然前向', 'native':'冻结确认原生干预及恢复'}[stage],
        objective='区分生效目标、有效备选和作废色位，并用真实 BF16 写入检验单元作用。',
        principle='原生 G/H/U/A、同位置单颗写入与输出、同题恢复、按整家族配对。',
        hypothesis='目标触发门和值，备选主要触发值，作废项近零；技术校准仅检验执行。',
        alternatives='词形、位置、剂量舍入、候选共享、整体输出变化与单元写入分离。',
        criteria=('技术门：32/32 原样、sham、恢复及原生乘积逐位一致；至少24个可测，'
                  '非近零样本两型对照联合成功率至少90%，实际剂量差不超过5%，正交余弦绝对值不超过0.10。'
                  if old else '严格使用本地冻结中的角色阈值、完整答案、匹配、恢复和家族同时区间。'),
        domains=['KN','RS'], family_ids=domain_families,
        dataset=dict(id='b39-u16269-role-frozen-f16be295', revision=stage+'-v1',
                     exposure='已公开开放旧题，仅技术门' if old else '仅本地冻结确认集，不触碰私有锁箱',
                     content_sha256=digest([r['input_sha256'] for r in rows]), split_manifest_sha256=digest(domain_families),
                     case_count=len(rows)),
        acquisition=dict(model_id='Qwen3-14B', model_snapshot=panel.SNAPSHOT,
                         tokenizer_sha256=panel.file_sha(panel.MODEL/'tokenizer.json'),
                         inputs_sha256=digest([r['input_ids'] for r in rows]), code_sha256=digest(source),
                         environment_sha256=digest(runtime), precision='native BF16 CUDA + CPU bounded pread',
                         seed=1626904, generation=dict(do_sample=False, thinking=False, max_new_tokens=0 if old else 8,
                                                       fixed_width=CAL_PAD if old else panel.PAD, batch=4, eos=list(panel.EOS)),
                         capture=dict(layers=[39], readouts=['last_prompt_token'], targets=['B39/U16269'],
                                      boundary='gate_proj/up_proj/down_proj input/residual/logits; '+stage)),
        analysis=dict(method_version='b39-u16269-role-'+stage+'-v1', code_sha256=digest(source),
                      scoring_sha256=scores, selection=dict(freeze_sha256=identity, calibration_sha256=calibration_digest,
                      stage=stage, calibration_parent=PARENT, budget_seconds=LIMITS[stage],
                      natural=mat['natural'], effect=mat['effect']), required_artifact_roles=list(CORE)))
    validate_plan(design)
    return design, source, runtime


def connection():
    return Client(token_file=TOKEN_FILE if TOKEN_FILE.is_file() else None)


def parent_identity(client):
    query = client.request('/runs?'+urlencode({'q':'16269','limit':100}))
    receipt = client.request('/runs/'+PARENT+'/receipt?verify=true')
    local = panel.read(panel.OLD_RESULT.parent/'server-receipt.json')
    if not (receipt['readback_verified'] and receipt['receipt_sha256'] == local['receipt_sha256']):
        raise ValueError('center historical receipt differs')
    indexed = {item['name']:item['sha256'] for item in receipt['artifacts']}
    if indexed.get('case_results.jsonl') != panel.file_sha(panel.OLD_RESULT):
        raise ValueError('historical case results differ from archived receipt')
    return dict(query=query, parent=PARENT, receipt_sha256=receipt['receipt_sha256'],
                parent_artifacts=len(indexed), questions_sha256=panel.file_sha(panel.OLD_QUESTIONS))


def register(client, stage, directory, rows, calibration_digest=None):
    if (directory/'registration.json').exists():
        raise FileExistsError('stage already has registration; inspect rather than duplicate')
    files = [Path(__file__), HERE/'b39_role_native.py', HERE/'b39_role_score.py', HERE/'b39_role_panel.py',
             HERE/'c022_bounded_bf16_reader.py', panel.ROOT/'tests/glm5/kv_bf_q14.py', panel.DESIGN]
    design, sources, runtime = plan_for(stage, rows, files, calibration_digest)
    directory.mkdir(parents=True, exist_ok=True)
    save(directory/'protocol.json', design)
    save(directory/'reproducibility.json', {'sources':sources,'runtime':runtime,'model_snapshot':panel.SNAPSHOT})
    save(directory/'historical-lookup.json', parent_identity(client))
    panel.atomic(directory/'questions.jsonl', b''.join(panel.canonical(row) for row in rows))
    for file in files:
        shutil.copyfile(file, directory/file.name)
    check = client.preflight(design)
    save(directory/'preflight.json', check)
    bans = {'same_acquisition_key','same_analysis_key'}
    if any(bans.intersection(item['reasons']) for item in check['matches']):
        raise ValueError('same frozen acquisition or analysis is already registered')
    run_id = EXPID + '-' + stage
    decision = 'independent_replication' if stage == 'calibration' else 'new_acquisition'
    reason = ('用户要求用已公开父档进行原样恢复与真实剂量校准，旧干预的匹配方法不同。'
              if stage == 'calibration' else '仅执行用户已授权的冻结确认集；原生校准已过门；锁箱维持封存。')
    registration = client.start(check, run_id, decision, reason, PARENT if stage == 'calibration' else '')
    if (registration['id'] != run_id or registration['state'] != 'running'
            or registration['plan_sha'] != digest(design)):
        raise ValueError('formal center registration differs')
    save(directory/'registration.json', registration)
    save(directory/'approval.json', dict(action='execute-U16269', freeze_sha256=panel.file_sha(panel.OUT/'freeze.json'),
             split='confirm', stage=stage, researcher_approval='current explicit user approval; no lockbox',
             preflight_id=check['preflight_id'], server_run_id=run_id, max_seconds=LIMITS[stage]))
    print(f'{stage} registered {run_id}; {len(check["matches"])} preflight matches', flush=True)
    return run_id


def receipt(client, directory, run_id, status, summary):
    def role(path):
        name = path.name
        if name in ('protocol.json','approval.json') or name.endswith('PREREG_v1.md'):
            return 'protocol'
        if name == 'questions.jsonl':
            return 'questions'
        if name == 'case_results.jsonl':
            return 'case_results'
        if name in ('conclusion.json','natural-score.json'):
            return 'results'
        if path.suffix == '.py':
            return 'script'
        if path.suffix == '.log':
            return 'log'
        if path.suffix == '.npz' or (path.suffix == '.zip' and '-native-' in name):
            return 'native_field'
        return 'reproducibility'
    manifest = directory/'artifacts.json'
    members = []
    for file in sorted(directory.iterdir()):
        if file.is_file() and file.name not in ('artifacts.json','server-receipt.json'):
            kind = role(file)
            members.append(dict(path=file.name, role=kind, retention='important' if kind=='native_field' else 'core'))
    save(manifest, dict(schema='research_test_files.v1', files=members))
    archive_summary = summary if isinstance(summary, str) else panel.canonical(summary).decode('utf-8').strip()
    value = client.submit(run_id, manifest, status, archive_summary)
    if not value['readback_verified']:
        raise RuntimeError('archive readback incomplete')
    print(f'{run_id} archived {len(value["artifacts"])} artifacts {value["receipt_sha256"]}', flush=True)
    return value


@contextmanager
def timed(log_path, max_seconds):
    tick = time.monotonic()
    last = tick-60
    label = 'initial'

    def clock():
        nonlocal last
        now = time.monotonic()
        if now-tick > max_seconds:
            raise TimeoutError('frozen calibration wall limit reached')
        if now-last >= 45:
            emit(label)
            last = now

    def emit(message):
        nonlocal label
        label = message
        line = f'{datetime.now().isoformat(timespec="seconds")} {message} elapsed={time.monotonic()-tick:.1f}s'
        print(line, flush=True)
        with log_path.open('a', encoding='utf-8') as log:
            log.write(line+'\n')

    yield clock, emit


def calibrate(directory, rows):
    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or snapshot(panel.MODEL) != panel.SNAPSHOT:
        raise RuntimeError('CUDA BF16 snapshot is required')
    predictor = panel.read(panel.OUT/'predictor.json')
    freeze_sha = panel.file_sha(panel.OUT/'freeze.json')
    old = {row['case_id']: row for row in panel.lines(panel.OLD_RESULT)}
    native.panel.PAD = CAL_PAD   # Calibration reproduces long archived input width, not the confirmation width.
    results = []
    with GpuLease(), torch.inference_mode(), timed(directory/'worker.log', LIMITS['calibration']) as (clock, emit):
        model = bounded_engine(Engine)()
        try:
            for start in range(0, len(rows), native.BATCH):
                pack = rows[start:start+native.BATCH]
                emit(f'calibration {start}/{len(rows)} CUDA allocated={torch.cuda.memory_allocated()} peak={torch.cuda.max_memory_allocated()}')
                hidden, attention, pos, caches, _, _ = native.prepare(model, pack, clock)
                with model.block(39) as layer:
                    post, mid, gu = native.unit_forward(model, layer, hidden, attention, pos, caches)

                    def render(field):
                        return (post+layer.mlp.down_proj(field))[:, -1].clone()

                    original = (post+layer.mlp(layer.post_attention_layernorm(post)))[:, -1].clone()
                    base = render(mid)
                    logits = model.logits(base)
                    action = mid.clone()
                    action[:, -1, panel.UNIT] = mid[:, -1, panel.UNIT].clone()
                    sham = render(action)
                    action[:, -1, panel.UNIT] = 0
                    zero = render(action)
                    action[:, -1, panel.UNIT] = mid[:, -1, panel.UNIT]
                    restored = render(action)
                    random, sel_random = native.choose_rotation(base, zero, [r['case_id'] for r in pack])
                    matched, sel_unit = native.choose_units(model, layer, mid, base, zero, render,
                                                             predictor['matched_units'], clock)
                    branches = dict(original=original, base=base, sham=sham, zero=zero, restored=restored,
                                    rotation=random, matched_unit=matched)
                    votes = {key:model.logits(value) for key,value in branches.items()}
                    geometry = {key:native.rendered_np(value) for key,value in branches.items()}
                    for i, row in enumerate(pack):
                        target = (geometry['zero'][i]-geometry['base'][i]).astype(float)
                        dose = float(np.linalg.norm(target))
                        checks = {}
                        for key, choice in (('rotation',sel_random[i]),('matched_unit',sel_unit[i])):
                            delta = (geometry[key][i]-geometry['base'][i]).astype(float)
                            measured = float(np.linalg.norm(delta))
                            rel = abs(measured-dose)/dose if dose else None
                            angle = abs(float(np.dot(delta,target))/(dose*measured)) if dose and measured else None
                            ok = (choice is not None and rel is not None and rel <= .05 and
                                  (key != 'rotation' or (angle is not None and angle <= .10)))
                            checks[key] = dict(dose=measured, rel=rel, cosine=angle, passed=bool(ok), selection=choice)
                        exact = {key:(native.bits_equal(branches[key][i],base[i]) and native.bits_equal(votes[key][i],logits[i]))
                                 for key in ('original','sham','restored')}
                        baseline = old[row['case_id']]['unit']
                        result = dict(case_id=row['case_id'], family=row['family'], frame=row['frame'],
                                      input_sha256=row['input_sha256'], target_dose=dose, controls=checks,
                                      geometry_comparable=dose >= .01, exact=exact,
                                      native_product_exact=native.bits_equal(gu[i,1]*gu[i,2],gu[i,3]),
                                      natural_G_H_U_A=native.rendered_np(gu[i]).tolist(),
                                      historical_same_G_U_A=[float(gu[i,j])==baseline[attr]
                                                              for j,attr in ((0,'G'),(2,'U'),(3,'A'))])
                        results.append(result)
                    output = io.BytesIO()
                    np.savez_compressed(output, **{f'residual_{k}':v for k,v in geometry.items()},
                                        **{f'logits_{k}':native.rendered_np(v) for k,v in votes.items()},
                                        unit=native.rendered_np(gu))
                    panel.atomic(directory/f'calibration-{start//4:02d}.npz', output.getvalue())
                    panel.atomic(directory/'case_results.jsonl',b''.join(panel.canonical(r) for r in results))
                emit(f'calibration {start+4}/{len(rows)} completed')
        finally:
            model.close()
    measurable = [r for r in results if r['geometry_comparable']]
    matched = [r for r in measurable if all(x['passed'] for x in r['controls'].values())]
    n_exact = sum(all(x['exact'].values()) and x['native_product_exact'] for x in results)
    report = dict(technical_gate_passed=bool(len(results)==32 and n_exact==32 and len(measurable)>=24
                  and len(matched)/len(measurable)>=.90), cases=len(results), bit_exact=n_exact,
                  informative=len(measurable), both_controls_matched=len(matched), scientific_scores_computed=False,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(), freeze_sha256=freeze_sha,
                  source_scope='already exposed parent inputs; standard calibration only')
    for key in ('rotation','matched_unit'):
        study = [r['controls'][key] for r in measurable]
        report[key] = dict(passed=sum(r['passed'] for r in study),
                           relative_error_median=float(np.median([r['rel'] for r in study])) if study else None)
    return report


def calibrate_stage():
    rows = old_panel()
    gate = panel.check_write(BASE, 2*2**30, operation='U16269 开放题校准')
    directory = gate/'calibration'
    client = connection()
    ready = directory/'registration.json'
    if ready.exists() and not (directory/'conclusion.json').exists():
        registration = panel.read(ready)
        run_id = registration['id']
        checked = client.request('/runs/'+run_id)
        if run_id != EXPID+'-calibration' or checked.get('state') != 'running':
            raise RuntimeError('calibration is not a resumable registered run')
    else:
        run_id = register(client,'calibration',directory,rows)
    try:
        result = calibrate(directory, rows)
        status = 'completed' if result['technical_gate_passed'] else 'failed'
    except Exception as error:
        status = 'failed'
        result = dict(technical_gate_passed=False, error_type=type(error).__name__, error=str(error),
                      scientific_scores_computed=False)
        if not (directory/'case_results.jsonl').exists():
            panel.atomic(directory/'case_results.jsonl', b'')
        if not (directory/'worker.log').exists():
            panel.atomic(directory/'worker.log', (str(error)+'\n').encode())
    save(directory/'conclusion.json', result)
    receipt(client, directory, run_id, status, {'technical_gate_passed':result['technical_gate_passed'],
                                               'scientific_scores_computed':False,
                                               'reason':result.get('error','technical calibration only')})
    print(result, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('register-calibration','calibration'))
    arg = cli.parse_args()
    if arg.stage == 'register-calibration':
        register(connection(),'calibration',BASE/'calibration',old_panel())
    else:
        calibrate_stage()

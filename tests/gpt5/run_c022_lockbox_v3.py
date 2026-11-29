"""Register, execute once, and privately archive one approved C022 v3 stage."""

import argparse
import csv
from datetime import datetime
from importlib.metadata import version
import os
import platform
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from preflight_c022_lockbox_v3 import (APPROVAL_SHA, EXECUTION, FROZEN, MATERIALS, NODE_CREDENTIALS,
                                      approved_plan, center_checks)
from verify_c022_center_online import CENTER, OUT, ROOT, TOKEN_FILE, Center
from c022_lockbox_native import SEED, TARGET_UNIT, score_calibration_on_lockbox
from deploy.node_agent import GpuModelLock
from deploy.test_archive_client import Client, save
from deploy.storage_policy import checked_dir
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


WORKER = ROOT / 'tests/gpt5/run_c022_lockbox_capture_worker.py'
REQUIRED_ROLES = ['script', 'questions', 'protocol', 'case_results', 'results', 'log', 'reproducibility', 'native_field']
GOODFIRE_RETRY_DIR = 'goodfire-a-pread-retry'
GOODFIRE_RETRY_RUN = 'c022-private-v3-' + GOODFIRE_RETRY_DIR


def environment(approval):
    model = (ROOT / 'models/hf/Qwen3-14B').resolve(strict=True)
    verified = read(EXECUTION / 'verified-model-snapshot.json')
    if (verified['sha256'] != approval['model_snapshot'] or verified['path'] != str(model)
            or file_sha(model / 'tokenizer.json') != approval['tokenizer_sha256']):
        raise ValueError('local Qwen3-14B content audit missing or stale')
    args = ['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.free', '--format=csv,noheader,nounits']
    (name, driver, total, available), = csv.reader(subprocess.check_output(args, text=True).splitlines(), skipinitialspace=True)
    if name != 'NVIDIA GeForce RTX 5080' or int(available) < 8 * 1024:
        raise ValueError('trusted single RTX 5080 or necessary free VRAM not available')
    return model, {'node_id': approval['node_id'], 'gpu': name, 'driver': driver, 'vram_mib': int(total),
                   'python': platform.python_version(), 'platform': platform.platform(), 'backend': 'cuda',
                   'packages': {lib: version(lib) for lib in ('torch', 'numpy', 'transformers', 'safetensors')},
                   'placement': 'frozen layer-streamed BF16 engine', 'weight_file_io': 'pread'}


def exposure(panel):
    path = EXECUTION / 'center-exposure-refresh.private.json'
    frozen = read(MATERIALS / 'center-exposure-index.json')
    known = set(frozen['ids'])
    approved_runs = {'c022-goodfire-ft-0ac47f8f': ('goodfire', 'questions.json'),
                     'c022-colour-memory-ft-5d3ecefe': ('colour-memory', 'questions.jsonl')}
    fresh = {}
    for result in read(path)['queries']:
        for row in result['records']:
            key = row.get('id', row.get('record_id', row.get('run_id')))
            if key in known or (key and key.startswith('c022-private-v3-') and row.get('state') in ('running', 'completed', 'failed', 'interrupted')):
                continue
            if key not in approved_runs:
                raise ValueError('new center record requires separate exposure review: ' + str(key))
            lane, source = approved_runs[key]
            questions = (OUT / 'executed' / lane / 'retained' / source).read_text(encoding='utf-8').casefold()
            if any(row['taxon'].casefold() in questions for row in panel):
                raise ValueError('an approved discovery run exposed a private panel taxon')
            fresh[key] = {'lane': lane, 'questions_sha256': digest(questions)}
    return {'status': 'reviewed', 'reviewer': 'C022 执行前题族审计', 'center_history_sha256': file_sha(path),
            'new_records_checked': fresh, 'materials_audit_sha256': file_sha(MATERIALS / 'exposure-audit.private.json')}


def freeze_stage(lane, stage, directory, approval, env, goodfire_retry=False):
    config = approval['lanes'][lane]
    items_file = MATERIALS / (lane + '.items.json')
    intake = read(MATERIALS / (lane + '.intake.json'))
    tokens = read(MATERIALS / 'tokenizer-check.private.json')
    source_refs = None
    prereg = {'approval_sha256': APPROVAL_SHA, 'scoring': approval['scoring']}
    discoveries = read(FROZEN / 'discovery-panels.private.json')
    if stage == 'a':
        items = discoveries[lane]
        input_sha = approval['discovery_material_sha256']
        if lane == 'colour-memory':
            proof = EXECUTION / 'colour-discovery-source-readback.private.json'
            source_refs = read(FROZEN / 'discovery-colour-references.private.json')
            if (not read(proof)['verified'] or {x['item_id'] for x in read(proof)['rows']}
                    != {x['item_id'] for x in items}):
                raise ValueError('colour calibration sources have not been independently verified')
            shutil.copyfile(proof, directory / 'source-readback.json')
    else:
        previous = EXECUTION / (GOODFIRE_RETRY_DIR if goodfire_retry else lane + '-a')
        calibration = read(previous / 'conclusion.json')
        a_receipt = read(previous / 'server-receipt.json')
        if not calibration['discovery_gate_passed'] or a_receipt['archive_state'] != 'server_verified':
            raise ValueError('B capture requires a passed and privately archived A calibration')
        shutil.copyfile(previous / 'conclusion.json', directory / 'calibration.json')
        items = [case | token for case, token in zip(read(items_file), tokens['prompts'][lane], strict=True)]
        input_sha = file_sha(items_file)
        if lane == 'colour-memory':
            refs = MATERIALS / 'private-colour-references.json'
            source_refs = read(refs)['items']
            shutil.copyfile(refs, directory / refs.name)
            prereg['private_colour_references_sha256'] = file_sha(refs)
        baseline_names = ['constant', 'token_length', 'text_position']
        if lane == 'goodfire':
            baseline_names.extend(f'matched_{i:02d}' for i in range(1, 9))
        prereg.update(heldout_set='C022-v3-' + lane, feature_sources=intake['feature_candidates'],
                      baseline_names=baseline_names, pass_rule={'min_coverage': 1, 'min_score': .70, 'margin': .05},
                      discovery_receipt_sha256=a_receipt['receipt_sha256'],
                      calibration_sha256=file_sha(directory / 'calibration.json'))
    check = exposure(items)
    check['exposed_family_ids'] = sorted({item['family_id'] for rows in discoveries.values() for item in rows})
    prereg['exposure_audit'] = check
    save(directory / 'prereg.json', prereg)
    save(directory / 'questions.json', items)
    if source_refs is not None:
        save(directory / 'scoring-references.json', source_refs)
        save(directory / 'palette.json', tokens['candidate_basic_colour_first_token_ids'])
    metadata = {'lane': lane, 'stage': stage, 'scope': 'private-lockbox-native-v2' if stage == 'b' else 'private-lockbox-discovery',
                'approval_sha256': APPROVAL_SHA, 'unit': intake['unit'], 'input_sha256': input_sha,
                'prereg_sha256': file_sha(directory / 'prereg.json')}
    capture_code = {**approval['code_sha256'], WORKER.name: file_sha(WORKER),
                    'orchestrator': file_sha(ROOT / 'tests/gpt5/run_c022_lockbox_v3.py')}
    plan = {'schema': 'research_test_plan.v1', 'kind': 'real', 'title': f'C022 v3 {lane} · 私有 {stage.upper()} 阶段',
            'domains': ['KN'], 'family_ids': [item['family_id'] for item in items],
            'objective': '核对冻结上游摘要对独立题族原生目标的预测能力',
            'principle': 'Qwen3-14B BF16 固定读出后以属为独立单位检验秩相关',
            'hypothesis': '两维固定预测可在对应阶段过门',
            'alternatives': '预测仅来自词形或同层任意单元，或参考色在无档案提问中缺乏行为基础',
            'criteria': 'A 发现留一校准或 B 私有完整覆盖按批准清单判定，失败保留',
            'dataset': {'id': 'c022-v3-' + lane, 'revision': 'v3-' + stage, 'exposure': 'controlled private',
                        'content_sha256': input_sha, 'split_manifest_sha256': digest([item['item_id'] for item in items]),
                        'case_count': len(items)},
            'acquisition': {'model_id': 'Qwen3-14B', 'model_snapshot': approval['model_snapshot'],
                            'tokenizer_sha256': approval['tokenizer_sha256'], 'precision': 'bf16', 'seed': SEED,
                            'code_sha256': digest(capture_code), 'environment_sha256': digest(env),
                            'inputs_sha256': file_sha(directory / 'questions.json'), 'generation': approval['capture'],
                            'capture': {'layers': [20, 39], 'readouts': ['last_input'], 'boundary': approval['capture']['boundary'],
                                        'targets': [f'B39/U{TARGET_UNIT}'] if lane == 'goodfire' else []}},
            'analysis': {'method_version': 'c022-private-v3', 'code_sha256': digest(capture_code),
                         'selection': metadata, 'scoring_sha256': digest(prereg), 'required_artifact_roles': REQUIRED_ROLES}}
    validate_plan(plan)
    save(directory / 'protocol.json', plan)
    save(directory / 'environment.json', env)
    save(directory / 'code-manifest.json', capture_code)
    shutil.copyfile(WORKER, directory / WORKER.name)
    shutil.copyfile(ROOT / 'tests/gpt5/c022_lockbox_native.py', directory / 'c022_lockbox_native.py')
    return plan


def summarize_lockbox(lane, rows, directory):
    from math import fsum
    calibration = read(directory / 'calibration.json')
    program = calibration['program']
    prediction = []
    for row in rows:
        features = row['features']
        prediction.append(program['bias'] + fsum(weight * features[name] for name, weight in sorted(program['weights'].items())))
        row['baselines'] = {'constant': calibration['constant_prediction']}
        for name, coeffs in calibration['baseline_coefficients'].items():
            x = row['text_features'] if name == 'text_position' else [features['token_length']]
            if name.startswith('matched_'):
                x = [row['control_inputs'][str(coeffs['unit'])]]
            row['baselines'][name] = coeffs['bias'] + fsum(w*v for w, v in zip(coeffs['weights'], x, strict=True))
        row['frozen_prediction'] = prediction[-1]
    scores = score_calibration_on_lockbox(lane, [r['truth'] for r in rows], prediction,
                                         {name: [r['baselines'][name] for r in rows] for name in rows[0]['baselines']})
    return scores


def save_manifest(directory):
    names = {'questions.json': 'questions', 'protocol.json': 'protocol', 'case_results.json': 'case_results',
             'conclusion.json': 'results', 'worker.log': 'log', 'prereg.json': 'protocol',
             'native-lockbox-capture.json': 'native_field', WORKER.name: 'script', 'c022_lockbox_native.py': 'script',
             'preflight.json': 'reproducibility', 'environment.json': 'reproducibility', 'calibration.json': 'reproducibility',
             'capture-complete.json': 'reproducibility', 'code-manifest.json': 'reproducibility',
             'private-colour-references.json': 'evidence', 'scoring-references.json': 'evidence',
             'source-readback.json': 'evidence', 'palette.json': 'evidence', 'approval.json': 'reproducibility'}
    names['stage-status.json'] = 'reproducibility'
    names.update({p.name: 'native_field' for p in directory.glob('native-batch-*.npz')})
    path = directory / 'archive-files.json'
    save(path, {'schema': 'research_test_files.v1', 'files': [
        {'path': name, 'role': role, 'retention': 'important' if role == 'native_field' else 'core'}
        for name, role in names.items() if (directory / name).is_file()]})
    return path


def execute(lane, stage, goodfire_retry=False):
    approval = approved_plan()
    if goodfire_retry and lane != 'goodfire':
        raise ValueError('the pread retry approval applies only to Goodfire')
    model, env = environment(approval)
    center_checks()
    if stage == 'b' and any(not (EXECUTION / (name + '-a') / 'server-receipt.json').is_file()
                            for name in approval['lanes']):
        raise ValueError('both calibration stages must reach a recorded outcome before B')
    retry_a = goodfire_retry and stage == 'a'
    source_run_id = 'c022-private-v3-goodfire-a' if retry_a else ''
    client = Client(CENTER, token_file=TOKEN_FILE)
    original = None
    if retry_a:
        directory_original = EXECUTION / 'goodfire-a'
        original = client.request('/runs/' + source_run_id)
        receipt = client.request('/runs/' + source_run_id + '/receipt?verify=true')
        if (original['state'] != 'failed' or not receipt['readback_verified']
                or receipt['receipt_sha256'] != read(directory_original / 'server-receipt.json')['receipt_sha256']
                or 'case_results' not in receipt['missing_core_roles']
                or (directory_original / 'case_results.json').exists()):
            raise ValueError('Goodfire retry requires the original, verified zero-readout failure')
    directory_name = GOODFIRE_RETRY_DIR if retry_a else lane + '-' + stage
    directory = checked_dir(EXECUTION, 500 * 2**20, operation='C022 私有串行采集') / directory_name
    run_id = GOODFIRE_RETRY_RUN if retry_a else 'c022-private-v3-' + directory_name
    directory.mkdir(exist_ok=False)
    save(directory / 'approval.json', {'approved_plan_sha256': APPROVAL_SHA, 'approval_actor': 'researcher',
         'limits': approval['gpu_budget_seconds'], 'decision': 'approved through current researcher instruction',
         'goodfire_pread_retry': goodfire_retry, 'original_failed_run_id': source_run_id,
         'external_participation': False, 'recorded_at': datetime.now(ZoneInfo('America/Chicago')).isoformat()})
    plan = freeze_stage(lane, stage, directory, approval, env, goodfire_retry)
    if original:
        previous = original['plan']
        if (previous['dataset'] != plan['dataset'] or previous['family_ids'] != plan['family_ids']
                or previous['acquisition']['inputs_sha256'] != plan['acquisition']['inputs_sha256']
                or read(EXECUTION / 'goodfire-a/prereg.json')['scoring'] != read(directory / 'prereg.json')['scoring']):
            raise ValueError('retry changed frozen input or scoring')
    preflight = client.preflight(plan)
    save(directory / 'preflight.json', preflight)
    overlaps = {row['run_id'] for row in preflight['matches']
                if {'same_acquisition_key', 'shared_language_family'} & set(row['reasons'])}
    if overlaps != ({source_run_id} if retry_a else set()):
        raise ValueError('exact acquisition or same family already present in the private archive')
    if retry_a:
        source = '获批在同一批 20 个发现属上用已验收的 pread 完成技术重采。原测启动异常且没有逐题数据，原题、评分门和读取边界保持冻结。'
    elif stage == 'a':
        source = '校准材料与 v3 原题分属独立属，沿用正式 C022 模型快照及已核对读出边界。'
    else:
        source = '归档的独立发现校准已过门。本箱是此前未采集的 48 个留出属，沿用开封前冻结的程序和对照。'
    budget = approval['gpu_budget_seconds']['discovery_per_lane' if stage == 'a' else 'lockbox_per_lane']
    gpu_lock = GpuModelLock(str(model), run_id, wait=30)
    gpu_lock.acquire()
    status = 'completed'
    failure = None
    try:
        registered = client.start(preflight, run_id, 'recapture' if retry_a else 'new_acquisition', source, source_run_id)
        if registered['state'] != 'running' or registered['id'] != run_id:
            raise ValueError('C022 stage registration did not return the expected running state')
        save(directory / 'registration.json', registered)
        save(directory / 'run-permit.json', {'approval_sha256': APPROVAL_SHA, 'run_id': run_id, 'lane': lane,
             'stage': stage, 'budget_seconds': budget, 'model_path': str(model),
             'questions_sha256': file_sha(directory / 'questions.json')})
        started = time.monotonic()
        try:
            with (directory / 'worker.log').open('x', encoding='utf-8') as log:
                print(f'{lane}/{stage} · running privately · {budget}s · {directory / "worker.log"}', flush=True)
                task_env = dict(os.environ, HF_HUB_OFFLINE='1', TORCHINDUCTOR_CACHE_DIR=str(directory),
                                TRITON_CACHE_DIR=str(directory))
                subprocess.run([sys.executable, '-B', '-u', '-X', 'utf8', '-X', 'faulthandler', str(WORKER), str(directory)],
                               check=True, timeout=budget, stdout=log, stderr=subprocess.STDOUT, env=task_env)
        except subprocess.TimeoutExpired:
            status, failure = 'interrupted', 'hard GPU time limit reached'
        except subprocess.CalledProcessError as exc:
            status, failure = 'failed', f'capture worker failed with exit code {exc.returncode}'
        elapsed = time.monotonic() - started
    finally:
        gpu_lock.release()
    if stage == 'b' and status == 'completed':
        try:
            rows = read(directory / 'case_results.json')
            score = summarize_lockbox(lane, rows, directory)
            save(directory / 'conclusion.json', score)
            save(directory / 'native-lockbox-capture.json', {'schema': 'fleet_native_lockbox_capture.v1',
                 'run_id': run_id, 'model_snapshot': approval['model_snapshot'], 'tokenizer_sha256': approval['tokenizer_sha256'],
                 'unit': approval['lanes'][lane]['target'], 'rows': rows})
        except ValueError as exc:
            status, failure = 'failed', str(exc)
    if failure:
        save(directory / 'conclusion.json', {'failure': failure, 'opened': True, 'stage': stage})
    conclusion = read(directory / 'conclusion.json')
    save(directory / 'stage-status.json', {'run_id': run_id, 'archive_status': status, 'gpu_seconds': round(elapsed, 2),
         'budget_seconds': budget, 'failure': failure})
    manifest = save_manifest(directory)
    receipt = client.submit(run_id, manifest, status, 'C022 私有校准/锁箱，' + (failure or '原生字段采集完成'))
    if receipt['run_id'] != run_id or not receipt['readback_verified']:
        raise ValueError('server did not verify the archived artifacts')
    if status == 'completed' and receipt['archive_state'] != 'server_verified':
        raise ValueError('server archive is incomplete')
    print({'lane': lane, 'stage': stage, 'status': status, 'failure': failure, 'gpu_seconds': round(elapsed, 2),
           'receipt_sha256': receipt['receipt_sha256'], 'gate': conclusion.get('discovery_gate_passed'),
           'score': conclusion.get('score'), 'colour_correct': conclusion.get('colour_correct')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('a', 'b'))
    parser.add_argument('lane', choices=('goodfire', 'colour-memory'))
    parser.add_argument('--authorized-goodfire-retry', action='store_true')
    args = parser.parse_args()
    execute(args.lane, args.stage, args.authorized_goodfire_retry)

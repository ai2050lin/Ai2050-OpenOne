"""Run and privately archive the two approved C022 stages with a hard calibration gate."""

import argparse
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from c022_b20_residual_preflight import OUTPUT, RUN as ANALYSIS_RUN
from c022_b20_successor_capture import check_host
from c022_b20_successor_score import FROZEN_RULES, score
from preflight_c022_lockbox_v3 import NODE_CREDENTIALS
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center, check_center
from deploy.node_agent import GpuModelLock
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read, read_trust
from run_c022_lockbox_v3 import environment
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


APPROVAL_SHA = '14790febb24963705c864193a5c857f561c4e9dc7ef4f5a7102f2d5b172419fd'
BASE = OUTPUT / 'successor-execution'
PANEL = OUTPUT / 'new-panel-proposal'
STEM = 'c022-goodfire-b38-real-gu-96-v1-'
WORKER = ROOT / 'tests/gpt5/c022_b20_successor_capture.py'
READER = ROOT / 'tests/gpt5/c022_bounded_bf16_reader.py'
FIRST_RUN = STEM + 'calibration'
RESUME_RUN = STEM + 'calibration-resume'
CORE = ['script', 'questions', 'protocol', 'case_results', 'results', 'log', 'reproducibility', 'native_field']


def approve(stage):
    approval_file = PANEL / 'approval-draft.json'
    a = read(approval_file)
    if (file_sha(approval_file) != APPROVAL_SHA or file_sha(PANEL / 'proposed-questions.private.json') != a['proposed_questions_sha256']
            or file_sha(PANEL / 'formal-family-dedup.private.json') != a['official_dedup_sha256']
            or file_sha(OUTPUT / '新题族方案-待审批.md') != a['approval_document_sha256']
            or a['gpu_seconds'] != {'calibration': 480, 'confirmation_if_passed': 960, 'total': 1440}):
        raise ValueError('the approved material, protocol or budget no longer matches')
    split = 'calibration' if stage == 'calibration' else 'confirm'
    all_items = read(PANEL / 'proposed-questions.private.json')
    rows = [r for r in all_items if r['split'] == split]
    expected = a['calibration_families' if stage == 'calibration' else 'confirmation_families']
    assert len({r['family_id'] for r in all_items}) == len(all_items) == 96
    assert len(rows) == expected
    count = Counter((r['frame'], r['n_tokens']) for r in rows)
    assert all(count['museum', n] == count['field', n] for n in range(55, 60)) and sum(count.values()) == expected
    verified = read(BASE / 'verified-model-snapshot.json')
    model, env = environment(a | {'node_id': 'NODE-9391'})
    assert verified['sha256'] == a['model_snapshot'] and verified['path'] == str(model)
    return a, rows, model, env


def live_checks(center, archive, approval, items):
    check_center(center, '1.0.53')
    creds = read(NODE_CREDENTIALS)
    assert creds['node_id'] == 'NODE-9391' and creds['server'].rstrip('/') == CENTER
    read_trust(creds)
    stage_source = archive.request('/runs/' + ANALYSIS_RUN + '/receipt?verify=true')
    assert stage_source['archive_state'] == 'server_verified' and stage_source['readback_verified']
    assert stage_source['receipt_sha256'] == approval['source_analysis_receipt_sha256']
    assert not {'C022-v3-goodfire', 'C022-v3-colour-memory'} & {
        row['heldout_set'] for row in center.request('/api/fleet/heldout')['heldout']}
    known = {row['family_id'] for row in items} | {'taxon-genus:' + genus for row in items for genus in row['audited_genera']}
    read_runs = set()
    conflicts, offset = [], 0
    while True:
        query = {'snapshot': approval['model_snapshot'], 'domain': 'KN', 'limit': 200, 'offset': offset}
        response = archive.request('/runs?' + urlencode(query))
        records = response.get('runs', response.get('items', []))
        for run in records:
            read_runs.add(run['id'])
            overlap = known & set(run['plan']['family_ids'])
            if overlap:
                conflicts.append({'run_id': run['id'], 'families': sorted(overlap)})
        offset += len(records)
        if offset >= response['total']:
            break
        if not records or offset > 5000:
            raise ValueError('center deduplication read was interrupted')
    assert len(read_runs) == response['total']
    return {'archive_records_searched': len(read_runs), 'family_conflicts': conflicts,
            'source_receipt_sha256': stage_source['receipt_sha256'], 'trusted_node': 'NODE-9391',
            'external_participation': False, 'original_v3_boxes_opened': False}


def prepare(stage, directory, model, env, items, draft, calibration, resume=None, bounded=False):
    save(directory / 'questions.json', items)
    save(directory / 'environment.json', env)
    sources = [WORKER, ROOT / 'tests/gpt5/c022_b20_successor_score.py', Path(__file__).resolve(), ROOT / 'tests/glm5/kv_bf_q14.py',
               ROOT / 'tests/gpt5/c022_lockbox_native.py', ROOT / 'deploy/fleet_checker.py']
    if bounded:
        sources.append(READER)
    code = {path.relative_to(ROOT).as_posix(): file_sha(path) for path in sources}
    save(directory / 'code-manifest.json', code)
    if calibration is not None:
        previous = BASE / calibration['directory']
        if code != read(previous / 'code-manifest.json'):
            raise ValueError('execution code changed after calibration freeze')
        shutil.copyfile(previous / 'frozen-program.json', directory / 'frozen-program.json')
    for path in sources:
        shutil.copyfile(path, directory / path.name)
    budget = draft['gpu_seconds']['calibration' if stage == 'calibration' else 'confirmation_if_passed']
    start_index = 0 if resume is None else resume['reused_cases']
    new_items = items[start_index:]
    if resume is not None:
        budget = resume['remaining_budget_seconds']
    freeze = {'approved_draft_sha256': APPROVAL_SHA, 'source_analysis_receipt': draft['source_analysis_receipt_sha256'],
              'whole_panel_sha256': draft['proposed_questions_sha256'], 'stage': stage, 'runtime_s': budget,
              'calibration': calibration, 'recovery': resume, 'rule': FROZEN_RULES, 'external_participation': False,
              'original_v3_opened': False, 'fold_policy': 'match controls and fit ridge on training genera only'}
    save(directory / 'approved-stage.json', freeze)
    prompt_hash = file_sha(directory / 'questions.json')
    selection = {'stage': stage, 'target': 'B39/U5605', 'primary': 'last actual input B38 post-block residual',
                 'approval_sha256': APPROVAL_SHA, 'freeze_sha256': file_sha(directory / 'approved-stage.json')}
    plan = {'schema': 'research_test_plan.v1', 'kind': 'real', 'title': 'C022 Goodfire B38 原生 G/U 投影 · ' + stage,
            'domains': ['KN'], 'family_ids': [row['family_id'] for row in new_items],
            'objective': '用 B38 残差上的实际 G/U 权重方向预测未见属 B39/U5605 原生带符号激活',
            'principle': '同一输入位保存早晚残差及 G/U 原值，并用等预算匹配对照评估冻结预测',
            'hypothesis': 'B38 的原生目标 G/U 投影可以在独立属上超过同等输入基线',
            'alternatives': '只有 B39 原位可以复算，或目标方向与匹配投影等效',
            'criteria': '完整原题与原生 G/U 门；校准对照及预测通过后才允许确认；按批准门限逐项报告',
            'dataset': {'id': 'c022-goodfire-b38-real-gu-n96', 'revision': 'v1-' + stage + ('-resume' if resume else ''),
                        'content_sha256': prompt_hash, 'split_manifest_sha256': digest([r['item_id'] for r in new_items]),
                        'case_count': len(new_items), 'exposure': 'private genus-disjoint candidate panel'},
            'acquisition': {'model_id': 'Qwen3-14B', 'model_snapshot': draft['model_snapshot'],
                            'tokenizer_sha256': draft['tokenizer_sha256'], 'inputs_sha256': prompt_hash,
                            'environment_sha256': digest(env), 'code_sha256': digest(code), 'precision': 'bf16',
                            'seed': FROZEN_RULES['seed'], 'generation': {'do_sample': False, 'thinking': False,
                            'left_pad': 80, 'batch_max': 8, 'generated_tokens': 0, 'start_index': start_index,
                            'bf16_transport': 'bounded-32-MiB' if bounded else 'pread'},
                            'capture': {'layers': [20, 28, 36, 38, 39], 'readouts': ['last_actual_input'],
                                        'boundary': 'post-block B20/28/36/38, post-attention and post-normalization B39 MLP',
                                        'targets': ['B39/U5605', 'L21/D2320', 'L21/D4699', 'L21/D1666']}},
            'analysis': {'method_version': 'c022-b38-real-gu-v1-' + stage, 'code_sha256': digest(code),
                         'scoring_sha256': digest(FROZEN_RULES), 'selection': selection, 'required_artifact_roles': CORE}}
    validate_plan(plan)
    save(directory / 'protocol.json', plan)
    return plan, budget


def archive_run(archive, directory, run_id, status, result, *, extra_roles=None):
    roles = {'questions.json': 'questions', 'protocol.json': 'protocol', 'case_results.json': 'case_results',
             'captured-cases.json': 'case_results', 'conclusion.json': 'results', 'worker.log': 'log',
             'approved-stage.json': 'protocol', 'environment.json': 'reproducibility',
             'code-manifest.json': 'reproducibility', 'preflight.json': 'reproducibility',
             'family-dedup.json': 'reproducibility', 'capture-complete.json': 'reproducibility',
             'stage-status.json': 'reproducibility', 'frozen-program.json': 'reproducibility',
             'resume-lineage.json': 'reproducibility', 'weight-geometry-continuity.json': 'reproducibility',
             'host-preflight.json': 'reproducibility',
             'weight-geometry.npz': 'derived', 'bootstrap.npz': 'derived'}
    roles.update({p.name: 'script' for p in directory.glob('*.py')})
    roles.update({p.name: 'native_field' for p in directory.glob('native-*.npz')})
    roles.update({p.name: 'derived' for p in directory.glob('projections-*.npz')})
    if extra_roles:
        roles.update(extra_roles)
    names = [name for name in roles if (directory / name).is_file()]
    save(directory / 'archive-files.json', {'schema': 'research_test_files.v1', 'files': [
        {'path': name, 'role': roles[name], 'retention': 'important' if roles[name] in {'native_field', 'derived'} else 'core'}
        for name in names]})
    label = 'C022 新独立属 · ' + (result['failure'] or '原生读出及冻结预测门通过')
    receipt = archive.submit(run_id, directory / 'archive-files.json', status, label)
    assert receipt['readback_verified'] is True and receipt['run_id'] == run_id
    assert all(file_sha(directory / row['name']) == row['sha256'] for row in receipt['artifacts'])
    if status == 'completed':
        assert receipt['archive_state'] == 'server_verified'
    return receipt


def resume_checkpoint(archive, questions):
    directory = BASE / 'calibration'
    prior = archive.request('/runs/' + FIRST_RUN)
    r = archive.request('/runs/' + FIRST_RUN + '/receipt?verify=true')
    prev = read(directory / 'stage-status.json')
    recovery = read(directory / 'recovery-preparation.json')
    validation = read(directory / 'partial-native-review.json')
    if (prior['state'] != 'failed' or not r['readback_verified']
            or r['receipt_sha256'] != read(directory / 'readback.json')['receipt_sha256']
            or prev['gpu_seconds'] != recovery['failed_gpu_stage_seconds']
            or validation['native_checks_passed'] != 8 or validation['failure']['os_error'] != 1455
            or recovery['bounded_reader_sha256'] != file_sha(READER)
            or prior['plan']['analysis']['scoring_sha256'] != digest(FROZEN_RULES)
            or read(directory / 'code-manifest.json')['tests/gpt5/c022_b20_successor_score.py']
               != file_sha(ROOT / 'tests/gpt5/c022_b20_successor_score.py')
            or read(directory / 'questions.json') != questions):
        raise ValueError('the approved resume checkpoint no longer matches the reviewed 8-case failure')
    checkpoint = {name: file_sha(directory / name) for name in (
        'captured-cases.json', 'native-00.npz', 'projections-00.npz', 'weight-geometry.npz')}
    if any(not any(row['name'] == name and row['sha256'] == sha for row in r['artifacts'])
           for name, sha in checkpoint.items()):
        raise ValueError('inherited BF16 fields differ from the protected archive')
    assert len(read(directory / 'captured-cases.json')) == 8
    return {'prior_run_id': FIRST_RUN, 'prior_receipt_sha256': r['receipt_sha256'],
            'parent_gpu_seconds': prev['gpu_seconds'], 'reused_cases': 8,
            'remaining_budget_seconds': 400, 'source_hashes': checkpoint,
            'authorization': 'researcher approved continuing the specifically proposed 400-second bounded-read resume'}


def execute(stage, continuing=False):
    draft, items, model, env = approve(stage)
    center = Center(CENTER, TOKEN_FILE)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    checks = live_checks(center, archive, draft, items)
    exceptions = {FIRST_RUN} if continuing else set()
    conflicts = {row['run_id'] for row in checks['family_conflicts']}
    if conflicts != exceptions:
        save(BASE / f'{stage}-dedup-blocked.json', checks)
        raise ValueError('formal center already contains one of the selected genera')
    resume = resume_checkpoint(archive, items) if continuing else None
    checks['authorized_prior_partial_runs'] = sorted(exceptions)
    calibration = None
    bounded = continuing
    if stage == 'confirm':
        resumed = (BASE / 'calibration-resume/readback.json').is_file()
        previous = BASE / ('calibration-resume' if resumed else 'calibration')
        passed = read(previous / 'conclusion.json')
        if not passed['gate_passed'] or passed['n'] != 32:
            raise ValueError('the 64 confirmation genera remain sealed until calibration passes')
        calibration_id = RESUME_RUN if resumed else FIRST_RUN
        r = archive.request('/runs/' + calibration_id + '/receipt?verify=true')
        assert r['archive_state'] == 'server_verified' and r['readback_verified']
        program_sha = file_sha(previous / 'frozen-program.json')
        assert any(a['name'] == 'frozen-program.json' and a['sha256'] == program_sha for a in r['artifacts'])
        calibration = {'receipt': r['receipt_sha256'], 'program_sha256': program_sha,
                       'directory': previous.name, 'run_id': calibration_id}
        bounded = resumed
    host = check_host() if bounded else None
    if bounded:
        env.update(weight_file_io='bounded-32-MiB', windows_commit_logged=True)
    directory = checked_dir(BASE, int(.5*2**30), operation='C022 96 属正式原生采集') / (
        'calibration-resume' if continuing else stage)
    directory.mkdir(exist_ok=False)
    if resume:
        save(directory / 'resume-lineage.json', resume)
        for name in resume['source_hashes']:
            shutil.copyfile(BASE / 'calibration' / name, directory / name)
    if host is not None:
        save(directory / 'host-preflight.json', host)
    save(directory / 'family-dedup.json', checks)
    plan, budget = prepare(stage, directory, model, env, items, draft, calibration, resume, bounded)
    preflight = archive.preflight(plan)
    save(directory / 'preflight.json', preflight)
    overlapping_runs = {row['run_id'] for row in preflight['matches']
                        if {'same_acquisition_key', 'shared_language_family'} & set(row['reasons'])}
    if overlapping_runs != exceptions:
        raise ValueError('concurrent duplicate or shared genus discovered during stage registration')
    run_id = RESUME_RUN if continuing else STEM + stage
    gpu = GpuModelLock(str(model), run_id, wait=30)
    status, failure = 'completed', None
    with GpuLease():
        gpu.acquire()
        try:
            reason = ('已批准保留原 8 题，从第 9 题续采 24 个缺测属，改为分段传输相同 BF16 权重，材料和评分门保持冻结。'
                      if continuing else '复用既有原生读出工具，新增独立属与实际 G/U 投影；目标层和门限已获批。')
            reg = archive.start(preflight, run_id, 'recapture' if continuing else 'new_acquisition',
                                reason, FIRST_RUN if continuing else '')
            assert reg['state'] == 'running' and reg['id'] == run_id
            save(directory / 'registration.json', reg)
            save(directory / 'run-permit.json', {'run_id': run_id, 'stage': stage, 'expected_families': len(items),
                 'seconds': budget, 'capture_sha256': file_sha(WORKER), 'model_path': str(model),
                 'start_index': resume['reused_cases'] if resume else 0, 'bounded_reader': bounded})
            start = time.monotonic()
            child_env = dict(os.environ, HF_HUB_OFFLINE='1', TRITON_CACHE_DIR=str(directory), TORCHINDUCTOR_CACHE_DIR=str(directory))
            with (directory / 'worker.log').open('x', encoding='utf-8') as log:
                print(f'{run_id} started, timeout {budget}s. Log: {directory / "worker.log"}', flush=True)
                try:
                    subprocess.run([sys.executable, '-B', '-u', '-X', 'utf8', '-X', 'faulthandler', str(WORKER), str(directory)],
                                   timeout=budget, check=True, stdout=log, stderr=subprocess.STDOUT, env=child_env)
                except subprocess.TimeoutExpired:
                    status, failure = 'interrupted', 'approved GPU time ceiling reached'
                except subprocess.CalledProcessError as exc:
                    status, failure = 'failed', f'capture worker exit code {exc.returncode}'
            elapsed = time.monotonic() - start
        finally:
            gpu.release()
    if not failure:
        try:
            result = score(directory, stage)
        except (ValueError, OSError, KeyError, AssertionError) as exc:
            status, failure = 'failed', f'raw capture scoring or identity unavailable: {exc}'
    if failure:
        n = len(read(directory / 'captured-cases.json')) if (directory / 'captured-cases.json').exists() else 0
        result = {'gate_passed': False, 'failure': failure, 'n': n}
        save(directory / 'conclusion.json', result)
    save(directory / 'stage-status.json', {'run_id': run_id, 'execution_status': status,
         'gate_passed': result['gate_passed'], 'failure': result['failure'], 'gpu_seconds': round(elapsed, 2),
         'budget_seconds': budget, 'inherited_case_count': resume['reused_cases'] if resume else 0})
    receipt = archive_run(archive, directory, run_id, status, result)
    center.request('/api/test-archive/runs/' + run_id, public=True, expected=401)
    center.request('/api/test-archive/runs/' + run_id + '/receipt?verify=true', public=True, expected=401)
    for row in receipt['artifacts']:
        if row['role'] == 'native_field':
            center.request('/api/test-archive/objects/' + row['sha256'], public=True, expected=401)
    assert center.request('/api/fleet/state', public=True)['external_participation'] is False
    save(directory / 'readback.json', {'receipt_sha256': receipt['receipt_sha256'], 'archive_state': receipt['archive_state'],
         'readback_verified': True, 'artifact_count': len(receipt['artifacts']), 'anonymous_archive_status': 401,
         'external_participation': False, 'original_v3_boxes_opened': False})
    print({'stage': stage, 'result': result['gate_passed'], 'failure': result['failure'], 'n': result['n'],
           'gpu_seconds': round(elapsed, 2), 'raw_checks': result.get('gu_native_gate_n'),
           'receipt_sha256': receipt['receipt_sha256']}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('calibration', 'calibration-resume', 'confirm'))
    mode = parser.parse_args().stage
    execute('calibration' if mode == 'calibration-resume' else mode, continuing=mode == 'calibration-resume')

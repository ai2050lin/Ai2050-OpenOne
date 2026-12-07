"""Execute the two approved C022 capture batches and score only their verified union."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np

from c022_genus_frame_rank_audit import RUN as AUDIT, assert_sealed
from c022_b20_successor_capture import check_host, run as capture
from c022_genus_rank_validation_score import observations, score, technical
from draft_c022_genus_rank_validation import GATES, OUT, QUOTAS, ROOT, SNAPSHOT, TOKENIZER_SHA
from preflight_c022_lockbox_v3 import NODE_CREDENTIALS
from run_c022_b20_successor import CORE, archive_run, environment
from run_c022_genus_frame_transfer import readback
from run_c022_discovery_online import read, read_trust
from verify_c022_center_online import CENTER, TOKEN_FILE, Center
from deploy.node_agent import GpuModelLock
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


APPROVAL_SHA = '6b5767d686ff55446557e1e2f2aed6559ecc4e54f951b6c7fba8f6fafdd3b368'
PROPOSED = OUT / 'prospective'
EXECUTION = PROPOSED / 'execution'
RUN_PREFIX = 'c022-genus-rank-validation-3599-v1-'
WORKER = ROOT / 'tests/gpt5/c022_b20_successor_capture.py'
SOURCES = [Path(__file__).resolve(), WORKER, ROOT / 'tests/glm5/kv_bf_q14.py'] + [ROOT / 'tests/gpt5' / name for name in (
    'c022_genus_rank_validation_score.py', 'c022_genus_frame_rank_audit.py', 'draft_c022_genus_rank_validation.py',
    'c022_genus_frame_transfer_score.py', 'c022_b20_successor_score.py', 'c022_lockbox_native.py',
    'c022_bounded_bf16_reader.py', 'run_c022_lockbox_capture_worker.py', 'run_c022_b20_successor.py',
    'run_c022_genus_frame_transfer.py',
)]


def approved():
    path = PROPOSED / 'approval-draft.json'
    a = read(path)
    roster_path = PROPOSED / 'roster.private.json'
    models_path = PROPOSED / 'frozen-predictors.private.json'
    template = read(PROPOSED / 'draft-plan.private.json')
    preflight = read(PROPOSED / 'preflight.private.json')
    if (file_sha(path) != APPROVAL_SHA or file_sha(roster_path) != a['roster_sha256']
            or file_sha(models_path) != a['frozen_predictors_sha256'] or a['gates'] != GATES
            or a['preflight_id'] != preflight['preflight_id'] or preflight['plan_sha256'] != digest(template)
            or template['acquisition']['model_snapshot'] != SNAPSHOT or template['acquisition']['tokenizer_sha256'] != TOKENIZER_SHA
            or template['acquisition']['code_sha256'] != file_sha(ROOT / 'tests/gpt5/draft_c022_genus_rank_validation.py')):
        raise ValueError('approved plan, prompt manifest, predictor, or GPU cap hash differs')
    examples = read(roster_path)
    ids = [r['family_id'] for r in examples]
    if len(ids) != 96 or len(set(ids)) != 96 or ids != template['family_ids'] or digest(examples) != template['dataset']['content_sha256']:
        raise ValueError('the approved 96 distinct new genera do not align')
    models = read(models_path)
    for stage, quotas in QUOTAS.items():
        selected = [row for row in examples if row['chunk'] == stage]
        if len(selected) != 48 or any(sum(r['n_tokens'] == length for r in selected) != n for length, n in quotas.items()):
            raise ValueError('the frozen batch length counts do not match')
    return a, template, examples, models


def questions_for(examples, stage):
    items = []
    for index, pair in enumerate(row for row in examples if row['chunk'] == stage):
        order = ('museum', 'field') if index % 2 == 0 else ('field', 'museum')
        a, b = [pair['frames'][frame]['input_ids'] for frame in order]
        if len(a) != len(b) or sum(x != y for x, y in zip(a, b, strict=True)) != 7:
            raise ValueError('approved contrast changed')
        for frame in order:
            record = pair['frames'][frame]
            ids = record['input_ids']
            if (len(ids) != pair['n_tokens'] or pair['position'] != len(ids)-1
                    or ids[pair['position']] != pair['last_input_token_id'] or digest(ids) != record['input_ids_sha256']):
                raise ValueError('a frozen token sequence or readout differs')
            items.append({k: v for k, v in pair.items() if k != 'frames'} | record | {'frame': frame, 'split': stage})
    return items


def inspect_center(center, archive, items, models):
    assert_sealed(center)
    creds = read(NODE_CREDENTIALS)
    if creds['node_id'] != 'NODE-9391' or creds['server'].rstrip('/') != CENTER:
        raise ValueError('trusted node identity differs')
    read_trust(creds)
    receipt = archive.request('/runs/' + AUDIT + '/receipt?verify=true')
    if not receipt['readback_verified'] or receipt['receipt_sha256'] != models['audit_receipt_sha256']:
        raise ValueError('source analysis receipt differs')
    target_ids = {row['family_id'] for row in items}
    seen, conflicts = set(), []
    for offset in range(0, 6000, 200):
        page = archive.request('/runs?' + urlencode({'snapshot': SNAPSHOT, 'domain': 'KN', 'limit': 200, 'offset': offset}))
        for record in page.get('items', page.get('runs', [])):
            seen.add(record['id'])
            if target_ids & set(record['plan']['family_ids']):
                conflicts.append(record['id'])
        if len(seen) >= page['total']:
            break
        if not page.get('items', page.get('runs', [])):
            raise ValueError('center query ended prematurely')
    if len(seen) != page['total'] or conflicts:
        raise ValueError(f'genus overlap or incomplete registered-record coverage: {conflicts}')
    return {'records_checked': len(seen), 'historical_conflicts': conflicts, 'trusted_node': 'NODE-9391',
            'source_receipt_sha256': receipt['receipt_sha256'], 'old_seals_closed': True, 'external_participation': False}


def active_code():
    return {p.relative_to(ROOT).as_posix(): file_sha(p) for p in SOURCES}


def verified_batch(stage, archive, code):
    directory = EXECUTION / stage
    proof = read(directory / 'readback.json')
    outcome = read(directory / 'conclusion.json')
    receipt = archive.request('/runs/' + RUN_PREFIX + stage + '/receipt?verify=true')
    if (not outcome['technical_gate_passed'] or outcome['scientific_scores_computed'] or outcome['paired_genera'] != 48
            or outcome['native_checks'] != 96 or not proof['all_objects_read_back'] or code != read(directory / 'code-manifest.json')
            or not receipt['readback_verified'] or receipt['archive_state'] != 'server_verified'
            or receipt['receipt_sha256'] != proof['receipt_sha256']):
        raise ValueError(f'{stage} has no complete technical-only verified archive')
    artifact_hashes = {r['name']: r['sha256'] for r in receipt['artifacts']}
    if not all(file_sha(directory / name) == sha for name, sha in artifact_hashes.items()):
        raise ValueError(f'{stage} local archive objects differ from the official receipt')
    return {'stage': stage, 'run_id': receipt['run_id'], 'receipt_sha256': receipt['receipt_sha256'],
            'artifact_hashes': artifact_hashes}


def finalize_capture(stage, directory, center, archive):
    local = read(directory / 'stage-status.json')
    outcome = read(directory / 'conclusion.json')
    run_id = RUN_PREFIX + stage
    if local['run_id'] != run_id:
        raise ValueError('local state belongs to a different run')
    receipt = archive_run(archive, directory, run_id, local['status'],
                          {'failure': outcome.get('failure') or '仅技术核验通过，尚未进行科学评分'}, extra_roles={
                              'run-permit.json': 'protocol', 'registration.json': 'reproducibility',
                              'verified-model-snapshot.json': 'reproducibility', 'local-raw-manifest.json': 'reproducibility'})
    readback(center, directory, run_id, receipt)
    assert_sealed(center)
    print({'stage': stage, 'technical_gate_passed': outcome['technical_gate_passed'],
           'scientific_scores_computed': False, 'gpu_seconds': local['gpu_seconds'], 'objects': len(receipt['artifacts']),
           'receipt_sha256': receipt['receipt_sha256']}, flush=True)


def execute(stage):
    a, template, examples, models = approved()
    items = questions_for(examples, stage)
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    evidence = inspect_center(center, archive, items, models)
    code = active_code()
    previous = verified_batch('chunk_a', archive, code) if stage == 'chunk_b' else None
    model, env = environment({'model_snapshot': SNAPSHOT, 'tokenizer_sha256': TOKENIZER_SHA, 'node_id': 'NODE-9391'})
    snap_path = EXECUTION / 'verified-model-snapshot.json'
    snap = read(snap_path)
    if snap['sha256'] != SNAPSHOT or snap['path'] != str(model) or any(
            (model / name).stat().st_size != record['size'] for name, record in snap['files'].items()):
        raise ValueError('fresh model snapshot verification required')
    directory = checked_dir(EXECUTION, 2**29, operation='C022 新属倒序独立验证原场') / stage
    directory.mkdir(exist_ok=False)
    save(directory / 'questions.json', items)
    save(directory / 'code-manifest.json', code)
    save(directory / 'environment.json', env | {'weight_file_io': 'bounded-32-MiB', 'technical_only': True})
    save(directory / 'host-preflight.json', check_host())
    save(directory / 'family-dedup.json', evidence)
    for p in SOURCES:
        shutil.copyfile(p, directory / p.name)
    shutil.copyfile(snap_path, directory / snap_path.name)
    budget = GATES['budget_seconds'][stage]
    freeze = {'stage': stage, 'gpu_seconds_upper_limit': budget, 'combined_gpu_seconds_upper_limit': 960,
              'approved_at_checked': datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds'),
              'approval_sha256': APPROVAL_SHA, 'original_proposal_preflight_id': a['preflight_id'],
              'frozen_predictors_sha256': a['frozen_predictors_sha256'], 'whole_roster_sha256': a['roster_sha256'],
              'no_scoring_until_both': True, 'proposed_gates': GATES,
              'prior_batch_receipt': previous['receipt_sha256'] if previous else None}
    save(directory / 'approved-stage.json', freeze)
    plan = template | {'title': 'C022 新属排序反转 · 仅采集与原值核验 ' + stage,
                      'family_ids': sorted({r['family_id'] for r in items})}
    h = file_sha(directory / 'questions.json')
    plan['dataset'] = template['dataset'] | {'revision': stage+'-verified-v1', 'content_sha256': h,
        'case_count': len(items), 'split_manifest_sha256': digest(plan['family_ids'])}
    plan['acquisition'] = template['acquisition'] | {'inputs_sha256': h, 'code_sha256': digest(code),
        'environment_sha256': file_sha(directory / 'environment.json')}
    plan['analysis'] = template['analysis'] | {'method_version': RUN_PREFIX+stage+'-technical', 'code_sha256': digest(code),
        'selection': freeze, 'required_artifact_roles': CORE}
    validate_plan(plan)
    save(directory / 'protocol.json', plan)
    check = archive.preflight(plan)
    save(directory / 'preflight.json', check)
    if any(set(item['reasons']) & {'shared_language_family', 'same_acquisition_key'} for item in check['matches']):
        raise ValueError('execution-time preflight blocked overlapping stand-alone batch')
    run_id = RUN_PREFIX + stage
    failure, status = None, 'completed'
    lock = GpuModelLock(str(model), run_id, wait=30)
    with GpuLease():
        lock.acquire()
        try:
            reg = archive.start(check, run_id, 'new_acquisition', '研究者已批准 96 个新属按 48＋48 采集。该批仅验原值。')
            if reg['id'] != run_id or reg['state'] != 'running' or reg['plan_sha'] != digest(plan):
                raise ValueError('registered acquisition does not name the frozen batch')
            save(directory / 'registration.json', reg)
            save(directory / 'run-permit.json', {'run_id': run_id, 'stage': stage, 'expected_questions': len(items),
                'seconds': budget, 'capture_sha256': file_sha(WORKER), 'model_path': str(model),
                'bounded_reader': True, 'match_layer': 28, 'paired_projections': True})
            worker_env = dict(os.environ, HF_HUB_OFFLINE='1', TRITON_CACHE_DIR=str(directory), TORCHINDUCTOR_CACHE_DIR=str(directory))
            command = [sys.executable, '-B', '-u', '-X', 'utf8', '-X', 'faulthandler', __file__, stage, '--worker']
            with (directory / 'worker.log').open('x', encoding='utf-8') as log:
                print(run_id, 'started; technical-only, GPU ceiling', budget, 'seconds', flush=True)
                start = time.monotonic()
                try:
                    subprocess.run(command, timeout=budget, check=True, env=worker_env, stdout=log, stderr=subprocess.STDOUT)
                except subprocess.TimeoutExpired:
                    failure, status = 'approved GPU time ceiling reached', 'interrupted'
                except (OSError, subprocess.CalledProcessError) as err:
                    failure, status = f'worker did not complete: {err}', 'failed'
                gpu_seconds = time.monotonic() - start
        finally:
            lock.release()
    if not failure:
        try:
            result, geometry = technical(directory, stage)
            if previous:
                with np.load(EXECUTION / 'chunk_a/weight-geometry.npz', allow_pickle=False) as earlier:
                    if set(earlier.files) != geometry.keys() or any(not np.array_equal(earlier[k], v) for k, v in geometry.items()):
                        failure = 'frozen weight geometry differs across acquisitions'
            if not result['technical_gate_passed']:
                failure = 'native same-shape G/U, FP64 tolerance or BF16 product failed'
        except (ValueError, OSError, KeyError, AssertionError) as err:
            failure = f'technical verification failed: {err}'
    if failure:
        status = 'failed' if status == 'completed' else status
        result = {'stage': stage, 'technical_gate_passed': False, 'scientific_scores_computed': False, 'failure': failure}
    save(directory / 'conclusion.json', result)
    case_path = directory / 'captured-cases.json'
    if not case_path.exists():
        save(case_path, [])
    raw_list = {p.name: file_sha(p) for pat in ('native-*.npz', 'projections-*.npz') for p in sorted(directory.glob(pat))}
    save(directory / 'local-raw-manifest.json', raw_list)
    save(directory / 'stage-status.json', {'run_id': run_id, 'status': status, 'technical_gate_passed': result['technical_gate_passed'],
                                           'gpu_seconds': round(gpu_seconds, 2), 'gpu_budget_seconds': budget})
    finalize_capture(stage, directory, center, archive)


def archive_score(directory, center, archive):
    roles = {'questions.json': 'questions', 'protocol.json': 'protocol', 'case_results.json': 'case_results',
             'conclusion.json': 'results', 'rank-reversals.json': 'derived', 'bootstrap.npz': 'derived',
             'scoring.log': 'log', 'source-receipts.json': 'reproducibility', 'code-manifest.json': 'reproducibility',
             'frozen-predictors.private.json': 'reproducibility', 'preflight.json': 'reproducibility',
             'registration.json': 'reproducibility', 'score-status.json': 'reproducibility'}
    roles.update({p.name: 'script' for p in directory.glob('*.py')})
    manifest = directory / 'archive-files.json'
    save(manifest, {'schema': 'research_test_files.v1', 'files': [
        {'path': path, 'role': role, 'retention': 'core'} for path, role in roles.items() if (directory / path).is_file()]})
    result = read(directory / 'score-status.json')
    receipt = archive.submit(RUN_PREFIX + 'score', manifest, result['status'], '96 属两批技术档案合并后的唯一冻结科学评分。')
    if not receipt['readback_verified'] or receipt['archive_state'] != 'server_verified':
        raise ValueError('scoring archive is not fully verified')
    readback(center, directory, RUN_PREFIX + 'score', receipt)
    assert_sealed(center)
    print({'stage': 'score', 'status': result['status'], 'objects': len(receipt['artifacts']),
           'receipt_sha256': receipt['receipt_sha256']}, flush=True)


def unified_score():
    a, template, examples, models = approved()
    code = active_code()
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    assert_sealed(center)
    sources = {stage: verified_batch(stage, archive, code) for stage in QUOTAS}
    directory = checked_dir(EXECUTION, 2**29, operation='C022 两批验证统一评分') / 'score'
    directory.mkdir(exist_ok=False)
    anchor = archive.request('/runs/' + RUN_PREFIX + 'chunk_a')['plan']
    plan = template | {'title': 'C022 新属排序反转 · 两批统一评分', 'acquisition': anchor['acquisition']}
    plan['dataset'] = template['dataset'] | {'revision': 'verified-96-unified-v1'}
    plan['analysis'] = template['analysis'] | {'method_version': RUN_PREFIX+'score', 'code_sha256': digest(code),
                    'selection': {'gates': GATES, 'source_receipts': sources, 'approval_sha256': APPROVAL_SHA,
                                  'frozen_predictors_sha256': a['frozen_predictors_sha256']},
                    'required_artifact_roles': [role for role in CORE if role != 'native_field'] + ['derived']}
    validate_plan(plan)
    save(directory / 'protocol.json', plan)
    save(directory / 'questions.json', [row for stage in QUOTAS for row in questions_for(examples, stage)])
    save(directory / 'source-receipts.json', sources)
    save(directory / 'code-manifest.json', code)
    shutil.copyfile(PROPOSED / 'frozen-predictors.private.json', directory / 'frozen-predictors.private.json')
    for p in SOURCES:
        shutil.copyfile(p, directory / p.name)
    check = archive.preflight(plan)
    save(directory / 'preflight.json', check)
    if (any('same_analysis_key' in r['reasons'] for r in check['matches'])
            or not any(r['run_id'] == RUN_PREFIX+'chunk_a' and 'same_acquisition_key' in r['reasons'] for r in check['matches'])):
        raise ValueError('duplicate union score or missing verified acquisition anchor')
    reg = archive.start(check, RUN_PREFIX + 'score', 'analysis_only', '两批技术档案均读回通过，固定规则下统一评分，新增 GPU 0。', RUN_PREFIX + 'chunk_a')
    if reg['id'] != RUN_PREFIX+'score' or reg['state'] != 'running' or reg['plan_sha'] != digest(plan):
        raise ValueError('scoring registration was not bound')
    save(directory / 'registration.json', reg)
    with (directory / 'scoring.log').open('w', encoding='utf-8') as log:
        print(datetime.now(ZoneInfo('America/Chicago')).isoformat(), 'Both technical receipts verified; scoring 96 genera', file=log, flush=True)
        try:
            rows = observations({stage: EXECUTION / stage for stage in QUOTAS})
            if set(rows) != set(template['family_ids']):
                raise ValueError('complete native union differs from frozen roster')
            score(directory, rows, models, GATES)
        except (ValueError, OSError, KeyError, AssertionError) as err:
            status = 'failed'
            save(directory / 'conclusion.json', {'status': status, 'failure': str(err)})
            save(directory / 'case_results.json', [])
            save(directory / 'rank-reversals.json', [])
            print(status, str(err), file=log, flush=True)
        else:
            status = 'completed'
            print(status, '96/96 genera', file=log, flush=True)
    save(directory / 'score-status.json', {'status': status, 'gpu_forwards': 0})
    archive_score(directory, center, archive)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=(*QUOTAS, 'score'))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--worker', action='store_true')
    modes.add_argument('--archive-only', action='store_true')
    args = parser.parse_args()
    if args.worker:
        capture(EXECUTION / args.stage, execution_root=EXECUTION, match_layer=28, paired_projections=True)
    elif args.archive_only:
        center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
        if args.stage == 'score':
            archive_score(EXECUTION / 'score', center, archive)
        else:
            finalize_capture(args.stage, EXECUTION / args.stage, center, archive)
    elif args.stage == 'score':
        unified_score()
    else:
        execute(args.stage)

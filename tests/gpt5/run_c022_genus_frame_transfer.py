"""Run the approved paired C022 stages with private registration and verified readback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from preflight_c022_b28_genus_frame_transfer import GATES, STAGES
from draft_c022_b28_genus_frame_transfer import OUT, PARENT, ROOT, SNAPSHOT, TOKENIZER_SHA, exclusions
from c022_b20_successor_capture import check_host, run as capture
from c022_b28_b38_preflight import check_sealed
from c022_genus_frame_transfer_score import score
from preflight_c022_lockbox_v3 import NODE_CREDENTIALS
from run_c022_b20_successor import CORE, archive_run, environment
from run_c022_discovery_online import read, read_trust
from verify_c022_center_online import CENTER, TOKEN_FILE, Center, check_center
from deploy.node_agent import GpuModelLock
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


APPROVAL_SHA = '63f56430a29a5e2694b6ad551adce1ddef3f8096dd27416772c35bb89b03eaab'
RUN_PREFIX = 'c022-b28-b38-genus-frame-transfer-v1-'
EXECUTION = OUT / 'execution'
WORKER = ROOT / 'tests/gpt5/c022_b20_successor_capture.py'
SOURCES = [Path(__file__).resolve(), WORKER, ROOT / 'tests/glm5/kv_bf_q14.py'] + [
    ROOT / 'tests/gpt5' / name for name in (
        'c022_genus_frame_transfer_score.py', 'c022_b20_successor_score.py', 'c022_lockbox_native.py',
        'c022_bounded_bf16_reader.py', 'run_c022_lockbox_capture_worker.py',
        'run_c022_b20_successor.py',
        'preflight_c022_b28_genus_frame_transfer.py', 'draft_c022_b28_genus_frame_transfer.py',
    )]


def verify_approval(stage):
    approval_path = OUT / 'approval-draft.json'
    draft = read(approval_path)
    path = OUT / 'proposed-genus-roster.private.json'
    preflight = read(OUT / f'{stage}-preflight.private.json')
    draft_plan = read(OUT / f'{stage}-proposal.private.json')
    evidence = draft['preflights'][stage]
    if (file_sha(approval_path) != APPROVAL_SHA or file_sha(path) != draft['roster_sha256']
            or draft['gates'] != GATES or draft['snapshot'] != SNAPSHOT or draft['tokenizer_sha256'] != TOKENIZER_SHA
            or evidence != {'id': preflight['preflight_id'], 'plan_sha256': preflight['plan_sha256']}
            or evidence['plan_sha256'] != digest(draft_plan)):
        raise ValueError('approved budget, material, preflight, or scoring gate differs')
    center_data = read(OUT / 'center-dedup.private.json')
    prior_families, _, _ = exclusions(center_data)
    roster = read(path)
    if len({r['genus'] for r in roster}) != sum(STAGES.values()) or any(r['genus'] in prior_families for r in roster):
        raise ValueError('old or reserved genera or cross-stage overlap in the roster')
    planned = [r for r in roster if r['split'] == stage]
    if len(planned) != STAGES[stage] or digest(planned) != draft_plan['dataset']['content_sha256']:
        raise ValueError('the approved content by stage differs')
    items = []
    for index, pair in enumerate(planned):
        # Four genera per batch. Each sentence occupies each relative batch slot equally often.
        frames = ('museum', 'field') if index % 2 == 0 else ('field', 'museum')
        for frame in frames:
            row = pair['frames'][frame]
            if (digest(row['input_ids']) != row['input_ids_sha256'] or len(row['input_ids']) != pair['n_tokens']
                    or row['input_ids'][pair['position']] != pair['last_input_token_id']):
                raise ValueError('token identity or position mismatch in the material')
            items.append({k: v for k, v in pair.items() if k != 'frames'} | row | {'frame': frame})
    model, env = environment({'model_snapshot': draft['snapshot'], 'tokenizer_sha256': draft['tokenizer_sha256'],
                              'node_id': 'NODE-9391'})
    actual = read(EXECUTION / 'verified-model-snapshot.json')
    if actual['sha256'] != SNAPSHOT or actual['path'] != str(model) or any(
            (model / name).stat().st_size != record['size'] for name, record in actual['files'].items()):
        raise ValueError('fresh disk model snapshot verification is required')
    return draft, draft_plan, items, model, env


def live_checks(center, archive, items, mode):
    check_center(center, '1.0.53')
    check_sealed(center)
    center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent', expected=404)
    credentials = read(NODE_CREDENTIALS)
    if credentials['node_id'] != 'NODE-9391' or credentials['server'].rstrip('/') != CENTER:
        raise ValueError('trusted runner identity differs')
    read_trust(credentials)
    parent = read(PARENT / 'readback.json')
    receipt = archive.request('/runs/' + parent['run_id'] + '/receipt?verify=true')
    if (receipt['archive_state'] != 'server_verified' or not receipt['readback_verified']
            or receipt['receipt_sha256'] != parent['receipt_sha256']):
        raise ValueError('source Phase 3596 receipt differs')
    needed = {row['family_id'] for row in items}
    seen, hits = set(), []
    for offset in range(0, 6000, 200):
        query = urlencode({'snapshot': SNAPSHOT, 'domain': 'KN', 'limit': 200, 'offset': offset})
        page = archive.request('/runs?' + query)
        rows = page.get('items', page.get('runs', []))
        for row in rows:
            seen.add(row['id'])
            overlap = needed & set(row['plan']['family_ids'])
            if overlap:
                hits.append({'run_id': row['id'], 'overlap_n': len(overlap)})
        if len(seen) >= page['total']:
            break
        if not rows:
            raise ValueError('failed to enumerate protected prior registered families')
    if len(seen) != page['total'] or hits:
        raise ValueError(f'official family dedup rejected {mode}: {hits}')
    return {'old_confirmations_and_v3_sealed': True, 'external_participation': False, 'trusted_node': 'NODE-9391',
            'records_checked': len(seen), 'conflicts': hits, 'parent_receipt': parent['receipt_sha256']}


def code_manifest():
    return {path.relative_to(ROOT).as_posix(): file_sha(path) for path in SOURCES}


def calibration_gate(archive, code):
    prior = EXECUTION / 'calibration'
    result, proof = (read(prior / name) for name in ('conclusion.json', 'readback.json'))
    if not result['gate_passed'] or result['n'] != 40 or not proof['all_objects_read_back']:
        raise ValueError('independent capture remains closed by the calibration gate')
    if code != read(prior / 'code-manifest.json'):
        raise ValueError('bound worker or scoring sources changed after calibration')
    receipt = archive.request('/runs/' + RUN_PREFIX + 'calibration/receipt?verify=true')
    path = prior / 'frozen-program.json'
    program_sha = file_sha(path)
    if (receipt['archive_state'] != 'server_verified' or not receipt['readback_verified']
            or receipt['receipt_sha256'] != proof['receipt_sha256']
            or not any(r['name'] == path.name and r['sha256'] == program_sha for r in receipt['artifacts'])):
        raise ValueError('the frozen calibration model was not verified as an original archive artifact')
    return {'receipt_sha256': receipt['receipt_sha256'], 'program_sha256': program_sha, 'path': path}


def prepare(directory, stage, items, template, draft, env, code, evidence, previous):
    save(directory / 'questions.json', items)
    save(directory / 'environment.json', env)
    save(directory / 'code-manifest.json', code)
    save(directory / 'family-dedup.json', evidence)
    save(directory / 'host-preflight.json', check_host())
    shutil.copyfile(EXECUTION / 'verified-model-snapshot.json', directory / 'verified-model-snapshot.json')
    for src in SOURCES:
        shutil.copyfile(src, directory / src.name)
    if previous:
        path = directory / 'frozen-program.json'
        shutil.copyfile(previous['path'], path)
        if file_sha(path) != previous['program_sha256']:
            raise ValueError('copied calibration program differs')
    budget = GATES['budget_seconds']['calibration' if stage == 'calibration' else 'independent_if_calibration_passes']
    freeze = {'approval_sha256': APPROVAL_SHA, 'roster_sha256': draft['roster_sha256'], 'stage': stage, 'seconds': budget,
              'approved_at_checked': datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds'),
              'gates': GATES, 'original_preflight': draft['preflights'][stage],
              'previous_calibration': {k: v for k, v in previous.items() if k != 'path'} if previous else None,
              'gpu_budget_total': 1440, 'code_manifest_sha256': digest(code), 'prior_seals_closed': True}
    save(directory / 'approved-stage.json', freeze)
    input_sha = file_sha(directory / 'questions.json')
    plan = template | {'title': template['title'].replace('拟审 ', '')}
    plan['dataset'] = template['dataset'] | {'revision': stage+'-bound-v1', 'paired_question_order_sha256': input_sha}
    plan['acquisition'] = template['acquisition'] | {'inputs_sha256': input_sha, 'environment_sha256': digest(env),
                                                   'code_sha256': digest(code)}
    plan['analysis'] = template['analysis'] | {'method_version': 'c022-genus-frame-transfer-v1-'+stage,
        'code_sha256': digest(code), 'selection': freeze, 'required_artifact_roles': CORE}
    validate_plan(plan)
    save(directory / 'protocol.json', plan)
    return plan, budget


def readback(center, directory, run, receipt):
    center.request('/api/test-archive/runs/' + run, public=True, expected=401)
    natives = [row for row in receipt['artifacts'] if row['role'] == 'native_field']
    if natives:
        center.request('/api/test-archive/objects/' + natives[0]['sha256'], public=True, expected=401)

    def verify(row):
        body = Center(CENTER, TOKEN_FILE).request('/api/test-archive/objects/' + row['sha256'], raw=True)
        if len(body) != row['size'] or sha256(body).hexdigest() != row['sha256']:
            raise ValueError('server download differs: ' + row['name'])
        return row['name']

    with ThreadPoolExecutor(max_workers=4) as threads:
        names = list(threads.map(verify, receipt['artifacts']))
    check_sealed(center)
    center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent', expected=404)
    save(directory / 'readback.json', {'run_id': run, 'receipt_sha256': receipt['receipt_sha256'],
         'archive_state': receipt['archive_state'], 'all_objects_read_back': True, 'objects': names,
         'anonymous_status': 401, 'old_confirmations_and_v3_sealed': True, 'external_participation': False})


def finalize(stage, directory, archive, center):
    state, result = (read(directory / f) for f in ('stage-status.json', 'conclusion.json'))
    run = RUN_PREFIX + stage
    if state['run_id'] != run:
        raise ValueError('unexpected registered stage state')
    receipt = archive_run(archive, directory, run, state['status'], result, extra_roles={
        'run-permit.json': 'protocol', 'registration.json': 'reproducibility',
        'verified-model-snapshot.json': 'reproducibility',
    })
    readback(center, directory, run, receipt)
    print({'stage': stage, 'status': state['status'], 'gate_passed': result['gate_passed'],
           'passed_layers': result['passed_layers'], 'gpu_seconds': state['gpu_seconds'],
           'archive_objects': len(receipt['artifacts']), 'receipt_sha256': receipt['receipt_sha256']}, flush=True)


def execute(stage):
    draft, template, questions, model, env = verify_approval(stage)
    center = Center(CENTER, TOKEN_FILE)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    evidence = live_checks(center, archive, questions, stage)
    code = code_manifest()
    previous = calibration_gate(archive, code) if stage == 'independent' else None
    directory = checked_dir(EXECUTION, 2**29, operation='C022 双句式逐题原场采集') / stage
    directory.mkdir(exist_ok=False)
    env.update(weight_file_io='bounded-32-MiB', windows_commit_logged=True)
    plan, budget = prepare(directory, stage, questions, template, draft, env, code, evidence, previous)
    preflight = archive.preflight(plan)
    save(directory / 'preflight.json', preflight)
    if any({'same_acquisition_key', 'shared_language_family'} & set(row['reasons']) for row in preflight['matches']):
        raise ValueError('a prior acquisition or overlapping genus appeared during bound preflight')
    run = RUN_PREFIX + stage
    gpu = GpuModelLock(str(model), run, wait=30)
    status, failure = 'completed', None
    with GpuLease():
        gpu.acquire()
        try:
            registration = archive.start(preflight, run, 'new_acquisition', '研究者批准新属同种同长双句式，按阶段冻结门和额度。')
            if registration['state'] != 'running' or registration['id'] != run or registration['plan_sha'] != digest(plan):
                raise ValueError('registered run did not match the bound plan')
            save(directory / 'registration.json', registration)
            save(directory / 'run-permit.json', {'run_id': run, 'stage': stage, 'expected_questions': len(questions),
                 'seconds': budget, 'capture_sha256': file_sha(WORKER), 'model_path': str(model),
                 'bounded_reader': True, 'match_layer': 28, 'paired_projections': True})
            worker_env = dict(os.environ, HF_HUB_OFFLINE='1', TRITON_CACHE_DIR=str(directory), TORCHINDUCTOR_CACHE_DIR=str(directory))
            start = time.monotonic()
            with (directory / 'worker.log').open('x', encoding='utf-8') as log:
                print(f'{run} started, GPU cap {budget}s. Log: {directory / "worker.log"}', flush=True)
                try:
                    subprocess.run([sys.executable, '-B', '-u', '-X', 'utf8', '-X', 'faulthandler', __file__, stage, '--worker'],
                                   timeout=budget, check=True, env=worker_env, stdout=log, stderr=subprocess.STDOUT)
                except subprocess.TimeoutExpired:
                    status, failure = 'interrupted', 'approved GPU time ceiling reached'
                except (OSError, subprocess.CalledProcessError) as err:
                    status, failure = 'failed', f'capture worker did not complete: {err}'
            elapsed = time.monotonic() - start
        finally:
            gpu.release()
    if not failure:
        try:
            result = score(directory, stage)
        except (ValueError, OSError, KeyError, AssertionError) as err:
            status, failure = 'failed', f'approved scorer could not validate captured rows: {err}'
    if failure:
        path = directory / 'captured-cases.json'
        captured = read(path) if path.exists() else []
        result = {'gate_passed': False, 'passed_layers': [], 'n_questions': len(captured), 'failure': failure}
        save(directory / 'case_results.json', captured)
        save(directory / 'conclusion.json', result)
    save(directory / 'stage-status.json', {'run_id': run, 'status': status, 'gate_passed': result['gate_passed'],
         'failure': result['failure'], 'gpu_seconds': round(elapsed, 2), 'gpu_budget_seconds': budget})
    finalize(stage, directory, archive, center)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--worker', action='store_true')
    mode.add_argument('--archive-only', action='store_true')
    args = parser.parse_args()
    if args.worker:
        capture(EXECUTION / args.stage, execution_root=EXECUTION, match_layer=28, paired_projections=True)
    elif args.archive_only:
        finalize(args.stage, EXECUTION / args.stage, Client(CENTER, token_file=TOKEN_FILE), Center(CENTER, TOKEN_FILE))
    else:
        execute(args.stage)

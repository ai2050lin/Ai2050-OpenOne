"""Bind the approved C022 intervention, run stages serially, and verify private receipts."""

import argparse
from collections import defaultdict
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from c022_b20_successor_capture import check_host
from c022_genus_frame_rank_audit import assert_sealed
from c022_genus_layer_contribution import OUT, RUN, checked_receipt
from c022_native_intervention_score import score, technical
from deploy.node_agent import GpuModelLock
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from draft_c022_genus_native_intervention import BUDGET, CONDITIONS, GATES
from run_c022_b20_successor import CORE, archive_run, environment
from run_c022_discovery_online import read
from run_c022_genus_frame_transfer import readback
from run_c022_genus_rank_validation import EXECUTION as PREVIOUS
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center


PROPOSAL = OUT / 'native-proposal'
BASE = OUT / 'native-execution'
PREFIX = 'c022-native-local-write-and-choice-v1-'
APPROVAL_SHA = 'a8240762bd313eca423b77bcccf7e4d76509a0ed9974c0c355429942e4b94ade'
WORKER = Path(__file__).with_name('c022_native_intervention_worker.py')
SOURCES = [Path(__file__), WORKER, Path(__file__).with_name('c022_native_intervention_score.py'),
           Path(__file__).with_name('draft_c022_genus_native_intervention.py'),
           Path(__file__).with_name('c022_bounded_bf16_reader.py'), Path(__file__).with_name('c022_b20_successor_capture.py'),
           Path(__file__).with_name('c022_b20_successor_score.py'), Path(__file__).with_name('c022_genus_frame_rank_audit.py'),
           ROOT / 'tests/glm5/kv_bf_q14.py']
ASSETS = {'calibration': 'calibration.private.json', 'confirmation': 'confirmation.private.json', 'palette': 'palette.private.json',
          'wrong_genus': 'wrong-genus.private.json', 'protocol_spec': '干预方案-待审批.md'}


def checked_approval():
    approval = read(PROPOSAL / 'approval-draft.json')
    plan = read(PROPOSAL / 'draft-plan.private.json')
    preflight = read(PROPOSAL / 'preflight.private.json')
    if (file_sha(PROPOSAL / 'approval-draft.json') != APPROVAL_SHA or preflight['preflight_id'] != approval['preflight_id']
            or digest(plan) != approval['plan_sha256'] or preflight['plan_sha256'] != approval['plan_sha256']
            or approval['gates'] != GATES or approval['budget'] != BUDGET or approval['conditions'] != CONDITIONS):
        raise ValueError('approved proposal, gates or time ceilings differ')
    for key, file in ASSETS.items():
        if file_sha(PROPOSAL / file) != approval[key+'_sha256']:
            raise ValueError(f'approved artifact identity differs: {key}')
    return approval, plan


def material(stage):
    panel = read(PROPOSAL / ASSETS[stage])
    items = []
    groups = defaultdict(list)
    for pair in panel:
        family = pair['family_id']
        first, second = (pair['frames'][frame] for frame in ('museum', 'field'))
        left, right = first['input_ids'], second['input_ids']
        if (len(left) != len(right) or not 55 <= len(left) <= 59 or left[-1] != right[-1]
                or sum(a != b for a, b in zip(left, right, strict=True)) != 7):
            raise ValueError('not an equal-length approved frame pair')
        groups[len(left)].append(family)
        for frame, row in (('museum', first), ('field', second)):
            ids = row['input_ids']
            if digest(ids) != row['input_ids_sha256']:
                raise ValueError('approved input fingerprint differs')
            items.append(row | {'family_id': family, 'frame': frame, 'split': stage, 'n_tokens': len(ids),
                               'position': len(ids)-1, 'last_input_token_id': ids[-1]})
    if len(panel) != GATES['technical'][stage+'_genera'] or len({r['family_id'] for r in panel}) != len(panel):
        raise ValueError('approved panel count mismatch')
    wrong = read(PROPOSAL / ASSETS['wrong_genus']) if stage == 'confirmation' else {
                    a: b for bucket in groups.values() if len(bucket)>1 for a,b in zip(bucket, bucket[1:]+bucket[:1], strict=True)}
    return items, wrong


def source_and_dedup(center, archive, approval, items, stage):
    assert_sealed(center)
    parent = checked_receipt(archive, RUN, approval['source_receipt_sha256'], OUT, ('case_results.json','missed_pairs.json','questions.json'))
    from urllib.parse import urlencode
    from preflight_c022_lockbox_v3 import NODE_CREDENTIALS
    from run_c022_discovery_online import read_trust

    node = read(NODE_CREDENTIALS)
    if node['node_id'] != 'NODE-9391' or node['server'].rstrip('/') != CENTER:
        raise ValueError('trusted production node identity differs')
    read_trust(node)
    families = {r['family_id'] for r in items}
    conflicts, found = {}, set()
    for offset in range(0, 6000, 200):
        page = archive.request('/runs?' + urlencode({'snapshot': approval['model_snapshot'], 'domain': 'KN', 'limit': 200,'offset':offset}))
        for row in page['items']:
            found.add(row['id'])
            overlap = families.intersection(row['plan']['family_ids'])
            if overlap:
                conflicts[row['id']] = sorted(overlap)
        if len(found) >= page['total'] or not page['items']:
            break
    if len(found) != page['total'] or (stage == 'confirmation' and conflicts):
        raise ValueError('center query incomplete, or confirmation family overlaps registered records')
    if stage == 'calibration' and set(conflicts.get(RUN, [])) != families:
        raise ValueError('old technical genera are not present in the approved parent')
    return {'source': parent, 'archive_records_checked': len(found), 'historical_overlaps': conflicts,
            'overlaps_expected_for_calibration': stage == 'calibration', 'external_participation': False, 'original_seals_closed': True}


def calibration_lineage(archive, code):
    directory = BASE / 'calibration'
    gate = read(directory / 'conclusion.json')
    proof = read(directory / 'readback.json')
    if (not gate['technical_gate_passed'] or gate['scientific_scores_computed'] or gate['matched_genera'] < 10
            or not proof['all_objects_read_back'] or read(directory / 'code-manifest.json') != code):
        raise ValueError('successful calibration with the same code and verified readback is required')
    return checked_receipt(archive, PREFIX+'calibration', proof['receipt_sha256'], directory,
                           ('conclusion.json','stage-status.json','matched-units.json','weight-geometry.npz','code-manifest.json'))


def finalize(center, archive, directory):
    status = read(directory / 'stage-status.json')
    receipt = archive_run(archive, directory, status['run_id'], status['status'],
               {'failure': status['reason'] or '冻结技术核验完成，科学判定及限制见 conclusion.json'}, extra_roles={
                   'run-permit.json': 'protocol', 'registration.json': 'reproducibility', 'matched-units.json': 'reproducibility',
                   'wrong-genus.json': 'reproducibility', 'palette.json': 'reproducibility', 'verified-model-snapshot.json': 'reproducibility',
                   'counterexamples.json': 'derived', 'calibration-lineage.json': 'reproducibility', 'approval-draft.json': 'protocol',
                   'local-raw-manifest.json': 'reproducibility', 'approved-method.md': 'protocol', 'source-verification.json':'reproducibility'})
    readback(center, directory, status['run_id'], receipt)
    assert_sealed(center)
    print(status | {'receipt_sha256': receipt['receipt_sha256'], 'readback_objects': len(receipt['artifacts'])}, flush=True)


def execute(stage):
    approval, template = checked_approval()
    items, wrong = material(stage)
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    info = source_and_dedup(center, archive, approval, items, stage)
    code = {p.resolve().relative_to(ROOT).as_posix(): file_sha(p) for p in SOURCES}
    lineage = calibration_lineage(archive, code) if stage == 'confirmation' else None
    model, env = environment(approval | {'node_id': 'NODE-9391'})
    verified = read(PREVIOUS / 'verified-model-snapshot.json')
    if (verified['sha256'] != approval['model_snapshot'] or verified['path'] != str(model)
            or any((model / name).stat().st_size != stamp['size'] for name, stamp in verified['files'].items())):
        raise ValueError('model snapshot differs from the approved calibration weights')
    seconds = BUDGET[stage+'_max_gpu_seconds']
    if lineage and read(BASE / 'calibration/stage-status.json')['gpu_seconds']+seconds > BUDGET['total_max_gpu_seconds']:
        raise ValueError('total GPU cap would be exceeded')
    directory = checked_dir(BASE, 2*2**30, operation='C022 私有原生干预') / stage
    directory.mkdir(exist_ok=False)
    save(directory / 'questions.json', items)
    save(directory / 'code-manifest.json', code)
    save(directory / 'family-dedup.json', info)
    save(directory / 'host-preflight.json', check_host())
    save(directory / 'environment.json', env | {'weight_file_io':'bounded-32-MiB', 'lm_head':'native BF16 whole vocab'})
    save(directory / 'wrong-genus.json', wrong)
    for p in SOURCES:
        shutil.copyfile(p, directory / p.name)
    shutil.copyfile(PROPOSAL / ASSETS['protocol_spec'], directory / 'approved-method.md')
    shutil.copyfile(PROPOSAL / 'approval-draft.json', directory / 'approval-draft.json')
    shutil.copyfile(PROPOSAL / ASSETS['palette'], directory / 'palette.json')
    shutil.copyfile(PREVIOUS / 'verified-model-snapshot.json', directory / 'verified-model-snapshot.json')
    if lineage:
        shutil.copyfile(BASE / 'calibration/matched-units.json', directory / 'matched-units.json')
        save(directory / 'calibration-lineage.json', lineage)
    h = file_sha(directory / 'questions.json')
    run_id = PREFIX + stage
    freeze = {'approved_at': datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds'),
              'approved_sha256': APPROVAL_SHA, 'proposal_preflight': approval['preflight_id'],
              'seconds': seconds, 'budget': BUDGET, 'gates': GATES, 'conditions': CONDITIONS, 'calibration': lineage,
              'matched_control_doses_fixed_before_base_outcomes': True, 'scoring_eligible': stage == 'confirmation'}
    save(directory / 'approved-stage.json', freeze)
    plan = template | {'title': 'C022 B28/B38 原生写入和首词 · '+('旧属技术校准' if stage=='calibration' else '独立新属确认'),
        'family_ids': sorted({r['family_id'] for r in items})}
    plan['dataset'] = template['dataset'] | {'revision': stage+'-approved-v1', 'content_sha256': h, 'case_count': len(items),
                 'split_manifest_sha256': digest(plan['family_ids']), 'exposure': 'old known counterexamples' if stage=='calibration' else '64 fresh protected genera'}
    plan['acquisition'] = template['acquisition'] | {'inputs_sha256': h, 'code_sha256': digest(code),
                 'environment_sha256': file_sha(directory / 'environment.json')}
    plan['analysis'] = template['analysis'] | {'method_version': run_id, 'code_sha256': digest(code),
                       'selection': freeze, 'required_artifact_roles': CORE}
    validate_plan(plan)
    save(directory / 'protocol.json', plan)
    check = archive.preflight(plan)
    save(directory / 'preflight.json', check)
    banned = {'same_acquisition_key','same_analysis_key'} | ({'shared_language_family'} if lineage else set())
    if any(banned.intersection(row['reasons']) for row in check['matches']):
        raise ValueError('center preflight detected duplicate or fresh-family overlap')
    old = None
    if stage == 'calibration':
        old = {entry['case_id']: entry for row in read(OUT / 'case_results.json') for entry in row['frames'].values()}
    lock = GpuModelLock(str(model), run_id, wait=30)
    status, failure = 'completed', None
    with GpuLease():
        lock.acquire()
        try:
            reg = archive.start(check, run_id, 'new_acquisition', '已获批准的原生写入实验；12 旧属先过冻结技术门，64 新属须单独核对。')
            if reg['id'] != run_id or reg['state'] != 'running' or reg['plan_sha'] != digest(plan):
                raise ValueError('center did not register the authorized plan')
            save(directory / 'registration.json', reg)
            save(directory / 'run-permit.json', {'run_id': run_id, 'stage': stage, 'genera': len(items)//2, 'seconds': seconds,
                    'worker_sha256': file_sha(WORKER), 'model_path': str(model)})
            environ = dict(os.environ, HF_HUB_OFFLINE='1', TRITON_CACHE_DIR=str(directory), TORCHINDUCTOR_CACHE_DIR=str(directory))
            command = [sys.executable,'-B','-u','-X','utf8','-X','faulthandler',str(WORKER),str(directory)]
            with (directory / 'worker.log').open('x', encoding='utf-8') as log:
                print(run_id, 'starting; max seconds', seconds, flush=True)
                tick = time.monotonic()
                try:
                    subprocess.run(command, timeout=seconds, env=environ, check=True, stdout=log, stderr=subprocess.STDOUT)
                except subprocess.TimeoutExpired:
                    failure, status = 'approved GPU ceiling reached', 'interrupted'
                except (OSError, subprocess.CalledProcessError) as error:
                    failure, status = f'GPU worker stopped: {error}', 'failed'
                elapsed = time.monotonic()-tick
        finally:
            lock.release()
    try:
        if failure:
            result = {'technical_gate_passed': False, 'scientific_scores_computed': False, 'failures': [failure]}
        else:
            result = technical(directory, len(items)//2, old)
            if lineage and file_sha(directory / 'weight-geometry.npz') != file_sha(BASE / 'calibration/weight-geometry.npz'):
                import numpy as np
                with np.load(directory / 'weight-geometry.npz') as current, np.load(BASE / 'calibration/weight-geometry.npz') as prior:
                    if current.files != prior.files or not all(np.array_equal(current[k], prior[k]) for k in current.files):
                        result['technical_gate_passed'] = False
                        result['failures'].append('calibration and confirmation native weight geometry differ')
            if not result['technical_gate_passed']:
                status, failure = 'failed', ' / '.join(result['failures'])
            elif stage == 'confirmation':
                result = score(directory, result, read(directory / 'palette.json')) | {'technical_gate_passed': True, 'scientific_scores_computed': True}
    except (ValueError, OSError, KeyError, AssertionError) as error:
        failure, status = f'CPU native verification or scoring failed: {error}', 'failed'
        result = {'technical_gate_passed': False, 'scientific_scores_computed': False, 'failures': [failure]}
    if not (directory / 'captured-cases.json').exists():
        save(directory / 'captured-cases.json', [])
    save(directory / 'conclusion.json', result)
    save(directory / 'stage-status.json', {'run_id': run_id, 'status': status, 'reason': failure,
         'gpu_seconds': round(elapsed, 2), 'budget_seconds': seconds, 'technical_gate_passed': result['technical_gate_passed']})
    save(directory / 'local-raw-manifest.json', {p.name: file_sha(p) for p in sorted(directory.glob('native-*.npz'))})
    finalize(center, archive, directory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('calibration','confirmation'))
    parser.add_argument('--archive-only', action='store_true')
    args = parser.parse_args()
    if args.archive_only:
        finalize(Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE), BASE / args.stage)
    else:
        execute(args.stage)

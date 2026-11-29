"""Execute the approved B28 40+80-genus panel with sealed, serial stages."""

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

from c022_b20_successor_capture import check_host
from c022_b28_b38_preflight import OUTPUT, RUN as ANALYSIS_RUN, check_sealed
from c022_b28_independent_score import RULES, score
from preflight_c022_lockbox_v3 import NODE_CREDENTIALS
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center, check_center
from deploy.node_agent import GpuModelLock
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_b20_successor import CORE, archive_run, environment
from run_c022_discovery_online import read, read_trust
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


APPROVAL_SHA = 'bba5590b73496281fc0270955d0984fe6e5d53984087541b61d169bf3f2ff974'
PANEL = OUTPUT / 'independent-proposal'
BASE = OUTPUT / 'independent-execution'
STEM = 'c022-goodfire-b28-real-gu-120-v1-'
WORKER = ROOT / 'tests/gpt5/c022_b20_successor_capture.py'
SCORER = ROOT / 'tests/gpt5/c022_b28_independent_score.py'
SOURCES = (Path(__file__).resolve(), WORKER, SCORER, ROOT / 'tests/gpt5/c022_b20_successor_score.py',
           ROOT / 'tests/gpt5/c022_bounded_bf16_reader.py', ROOT / 'tests/glm5/kv_bf_q14.py',
           ROOT / 'tests/gpt5/c022_lockbox_native.py', ROOT / 'deploy/fleet_checker.py')


def approval(stage):
    path = PANEL / 'approval-draft.json'
    draft = read(path)
    fixed = {PANEL / 'proposed-questions.private.json': draft['questions_sha256'],
             PANEL / 'formal-family-dedup.private.json': draft['dedup_sha256'],
             OUTPUT / 'B28独立验证方案-待审批.md': draft['proposal_sha256'],
             OUTPUT / 'b28-control-feasibility.private.json': draft['control_feasibility_sha256']}
    if (file_sha(path) != APPROVAL_SHA or not all(file_sha(p) == sha for p, sha in fixed.items())
            or draft['gpu_seconds'] != {'calibration': 480, 'independent_if_passed': 960, 'total': 1440}):
        raise ValueError('approval, material, proposal or budget hash changed')
    panel = read(PANEL / 'proposed-questions.private.json')
    if len(panel) != 120 or len({r['family_id'] for r in panel}) != 120:
        raise ValueError('independent family coverage differs from approval')
    questions = [row for row in panel if row['split'] == stage]
    expected = draft['calibration_n' if stage == 'calibration' else 'independent_n']
    quotas = [Counter(row['n_tokens'] for row in questions if row['frame'] == frame) for frame in ('museum', 'field')]
    if len(questions) != expected or quotas[0] != quotas[1] or sum(quotas[0].values()) != expected//2:
        raise ValueError('authorized stage or per-frame token counts do not match')
    model, env = environment(draft | {'node_id': 'NODE-9391'})
    freshly_verified = read(BASE / 'verified-model-snapshot.json')
    if freshly_verified['sha256'] != draft['model_snapshot'] or freshly_verified['path'] != str(model):
        raise ValueError('fresh Qwen3-14B file snapshot is required')
    return draft, questions, model, env


def inspect_center(center, archive, draft, questions):
    check_center(center, '1.0.53')
    check_sealed(center)
    credentials = read(NODE_CREDENTIALS)
    assert credentials['node_id'] == 'NODE-9391' and credentials['server'].rstrip('/') == CENTER
    read_trust(credentials)
    source = archive.request('/runs/' + ANALYSIS_RUN + '/receipt?verify=true')
    if (not source['readback_verified'] or source['archive_state'] != 'server_verified'
            or source['receipt_sha256'] != draft['source_analysis_receipt_sha256']):
        raise ValueError('approved discovery analysis receipt needs review')
    ids = {r['family_id'] for r in questions} | {'taxon-genus:' + alias for r in questions for alias in r['audited_genera']}
    hits, seen, offset = [], set(), 0
    while True:
        params = {'snapshot': draft['model_snapshot'], 'domain': 'KN', 'limit': 200, 'offset': offset}
        page = archive.request('/runs?' + urlencode(params))
        rows = page.get('runs', page.get('items', []))
        for row in rows:
            seen.add(row['id'])
            overlap = ids & set(row['plan']['family_ids'])
            if overlap:
                hits.append({'run_id': row['id'], 'families': sorted(overlap)})
        offset += len(rows)
        if offset >= page['total']:
            break
        if not rows or offset > 5000:
            raise ValueError('protected archive was not exhaustively paginated')
    assert len(seen) == page['total']
    return {'archive_records_searched': len(seen), 'family_conflicts': hits, 'trusted_node': 'NODE-9391',
            'source_receipt_sha256': source['receipt_sha256'], 'external_participation': False, 'original_seals_closed': True}


def build_plan(stage, directory, stage_questions, draft, env, frozen_calibration):
    save(directory / 'questions.json', stage_questions)
    source_hashes = {p.relative_to(ROOT).as_posix(): file_sha(p) for p in SOURCES}
    if frozen_calibration:
        first = BASE / 'calibration'
        if source_hashes != read(first / 'code-manifest.json'):
            raise ValueError('capture or score code changed after the calibration freeze')
        shutil.copyfile(first / 'frozen-program.json', directory / 'frozen-program.json')
    for p in SOURCES:
        shutil.copyfile(p, directory / p.name)
    save(directory / 'environment.json', env)
    save(directory / 'code-manifest.json', source_hashes)
    budget = draft['gpu_seconds']['calibration' if stage == 'calibration' else 'independent_if_passed']
    freeze = {'approval_sha256': APPROVAL_SHA, 'analysis_receipt_sha256': draft['source_analysis_receipt_sha256'],
              'question_panel_sha256': draft['questions_sha256'], 'stage': stage, 'gpu_budget_seconds': budget,
              'rules': RULES, 'frozen_calibration': frozen_calibration, 'external_participation': False,
              'prior_confirmation_and_v3_remain_sealed': True}
    save(directory / 'approved-stage.json', freeze)
    input_sha = file_sha(directory / 'questions.json')
    plan = {'schema': 'research_test_plan.v1', 'kind': 'real', 'title': 'C022 B28 原生 G/U 门控乘积 · ' + stage,
            'domains': ['KN'], 'family_ids': [row['family_id'] for row in stage_questions],
            'objective': '验证 B28 真实目标 G/U 乘积在独立属和两个句式内是否预测 B39/U5605',
            'principle': '同一分词边界读取 B28、B38 及 B39 原值；比较相同输入预算的匹配对照',
            'hypothesis': 'B28 乘积能在同句式内及总体超过包括 B38 乘积的同等预算对照',
            'alternatives': '句式差异或匹配权重已足以解释优势；B38 分项保留信息而乘积不利于排序',
            'criteria': '原生实测、20 个合格对照、冻结总体及句式内秩相关；确认另加配对区间门',
            'dataset': {'id': 'c022-goodfire-b28-real-gu-n120', 'revision': 'v1-' + stage, 'content_sha256': input_sha,
                        'split_manifest_sha256': digest([row['item_id'] for row in stage_questions]),
                        'case_count': len(stage_questions), 'exposure': 'private distinct-genus new stage'},
            'acquisition': {'model_id': 'Qwen3-14B', 'model_snapshot': draft['model_snapshot'],
                            'tokenizer_sha256': draft['tokenizer_sha256'], 'inputs_sha256': input_sha,
                            'environment_sha256': digest(env), 'code_sha256': digest(source_hashes), 'precision': 'bf16',
                            'seed': RULES['seed'], 'generation': {'do_sample': False, 'thinking': False, 'left_pad': 80,
                            'batch_max': 8, 'generated_tokens': 0, 'bf16_transport': 'bounded-32-MiB'},
                            'capture': {'layers': [28, 38, 39], 'readouts': ['last_actual_input'],
                                        'boundary': 'post-block B28/B38; B39 post-attention and post-normalized MLP input',
                                        'targets': ['B39/U5605']}},
            'analysis': {'method_version': 'c022-b28-real-gu-v1-' + stage, 'code_sha256': digest(source_hashes),
                         'scoring_sha256': digest(RULES), 'selection': {'stage': stage, 'target': 'B39/U5605',
                         'primary': 'same B28 RMS and text/frame controls for B28 vs B38 product',
                         'approval_sha256': APPROVAL_SHA, 'freeze_sha256': file_sha(directory / 'approved-stage.json')},
                         'required_artifact_roles': CORE}}
    validate_plan(plan)
    save(directory / 'protocol.json', plan)
    return plan, budget


def execute(stage):
    draft, questions, model, env = approval(stage)
    center = Center(CENTER, TOKEN_FILE)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    evidence = inspect_center(center, archive, draft, questions)
    if evidence['family_conflicts']:
        save(BASE / f'{stage}-dedup-blocked.json', evidence)
        raise ValueError('a planned genus already exists in the official archive')
    frozen_calibration = None
    if stage == 'independent':
        first = BASE / 'calibration'
        outcome = read(first / 'conclusion.json')
        if outcome['n'] != 40 or not outcome['gate_passed']:
            raise ValueError('the independent 80 remain sealed until the frozen calibration gate passes')
        proof = archive.request('/runs/' + STEM + 'calibration/receipt?verify=true')
        program_sha = file_sha(first / 'frozen-program.json')
        assert proof['archive_state'] == 'server_verified' and proof['readback_verified']
        assert any(row['name'] == 'frozen-program.json' and row['sha256'] == program_sha for row in proof['artifacts'])
        frozen_calibration = {'receipt_sha256': proof['receipt_sha256'], 'program_sha256': program_sha}
    memory = check_host()
    env.update(weight_file_io='bounded-32-MiB', windows_commit_logged=True)
    directory = checked_dir(BASE, 2**29, operation='B28 正式独立家族采集') / stage
    directory.mkdir(exist_ok=False)
    save(directory / 'host-preflight.json', memory)
    save(directory / 'family-dedup.json', evidence)
    plan, budget = build_plan(stage, directory, questions, draft, env, frozen_calibration)
    preflight = archive.preflight(plan)
    save(directory / 'preflight.json', preflight)
    if any({'same_acquisition_key', 'shared_language_family'} & set(row['reasons']) for row in preflight['matches']):
        raise ValueError('duplicate or overlapping genus appeared during preflight')
    run_id = STEM + stage
    gpu = GpuModelLock(str(model), run_id, wait=30)
    status, failure = 'completed', None
    with GpuLease():
        gpu.acquire()
        try:
            approved_at = datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds')
            why = '研究者已批准本阶段与上限。新增独立属检验 B28 原生方向相乘，旧确认组及锁箱不入模。'
            reg = archive.start(preflight, run_id, 'new_acquisition', why)
            assert reg['state'] == 'running' and reg['id'] == run_id
            save(directory / 'registration.json', reg)
            save(directory / 'run-permit.json', {'run_id': run_id, 'stage': stage, 'expected_families': len(questions),
                 'seconds': budget, 'capture_sha256': file_sha(WORKER), 'model_path': str(model),
                 'bounded_reader': True, 'match_layer': 28, 'authorization_logged_at': approved_at})
            start = time.monotonic()
            env = dict(os.environ, HF_HUB_OFFLINE='1', TRITON_CACHE_DIR=str(directory), TORCHINDUCTOR_CACHE_DIR=str(directory))
            with (directory / 'worker.log').open('x', encoding='utf-8') as out:
                print(f'{run_id} started, timeout {budget}s. Log: {directory / "worker.log"}', flush=True)
                try:
                    subprocess.run([sys.executable, '-B', '-u', '-X', 'utf8', '-X', 'faulthandler', str(WORKER),
                                    str(directory), '--b28'], timeout=budget, check=True, stdout=out, stderr=subprocess.STDOUT, env=env)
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
        rows = directory / 'captured-cases.json'
        result = {'n': len(read(rows)) if rows.exists() else 0, 'gate_passed': False, 'failure': failure}
        save(directory / 'conclusion.json', result)
    save(directory / 'stage-status.json', {'run_id': run_id, 'execution_status': status, 'gate_passed': result['gate_passed'],
         'failure': result['failure'], 'gpu_seconds': round(elapsed, 2), 'budget_seconds': budget})
    receipt = archive_run(archive, directory, run_id, status, result)
    center.request('/api/test-archive/runs/' + run_id, public=True, expected=401)
    for artifact in receipt['artifacts']:
        if artifact['role'] == 'native_field':
            center.request('/api/test-archive/objects/' + artifact['sha256'], public=True, expected=401)
    check_sealed(center)
    save(directory / 'readback.json', {'receipt_sha256': receipt['receipt_sha256'], 'archive_state': receipt['archive_state'],
         'readback_verified': True, 'artifact_count': len(receipt['artifacts']), 'anonymous_archive_status': 401,
         'prior_seals_closed': True, 'external_participation': False})
    print({'stage': stage, 'gate_passed': result['gate_passed'], 'failure': result['failure'], 'n': result['n'],
           'gpu_seconds': round(elapsed, 2), 'native_gate_n': result.get('native_gate_n'),
           'receipt_sha256': receipt['receipt_sha256']}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('calibration', 'independent'))
    execute(parser.parse_args().stage)

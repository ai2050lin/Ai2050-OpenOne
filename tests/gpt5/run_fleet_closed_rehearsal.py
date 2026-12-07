"""Run the closed fleet rehearsal, invited authorization and local contention on a fresh center."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import sqlite3
import tempfile
import threading
import time
from unittest.mock import patch

import httpx
import uvicorn
from fastapi import FastAPI

from deploy import fleet_service as fleet
from deploy.fleet_planner import Planner
from deploy.storage_policy import checked_dir, check_write
from deploy.test_archive_service import archive
from shared.dist_protocol import accounts
from shared.dist_protocol.test_archive import digest, file_sha

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'tests/gpt5/result/c022_goodfire_paired_frame_rank_audit_v1'
RUN = 'fleet-closed-archive-reuse-v1'
CONTRACT = {'hypothesis': '所查家族的原生乘积跨句式变化非负', 'prediction': '野外指南减博物馆 >= 0',
            'pass_criteria': '复算与档案原值相同', 'fail_criteria': '存在乘积跨句式变化小于零的家族'}
CARD = {'title': '复算归档的跨句式变化', 'goal': '核对两种句式下的乘积差',
        'domain': 'goodfire', 'method': '从冻结档案读取两个数值', 'novelty': '复算已记录的指标'}
ADMIN = {}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def call(client, method, path, status=200, *, token='', admin=False, doc=None, headers=None):
    headers = dict(ADMIN if admin else {}, **(headers or {}))
    if token:
        headers['X-Node-Token'] = token
    response = client.request(method, path, headers=headers, json=doc)
    if response.status_code != status:
        raise AssertionError(f'{method} {path} expected {status}, got {response.status_code}: {response.text[:600]}')
    return response.json()


def api(client, method, path, status=200, **kwargs):
    return call(client, method, '/api/fleet' + path, status, **kwargs)


def upload(repo, data: bytes):
    import hashlib

    sha = hashlib.sha256(data).hexdigest()
    state = repo.upload_init({'sha256': sha, 'size': len(data)}, 'sandbox-admin')
    if not state.get('available'):
        repo.upload_chunk(state['upload_id'], state['offset'], data[state['offset']:], 'sandbox-admin')
        repo.upload_finish(state['upload_id'], 'sandbox-admin')
    return sha


def archive_source():
    original = read(SOURCE / 'server-receipt.json')
    assert original['archive_state'] == 'server_verified' and original['readback_verified']
    proof = {key: val for key, val in original.items() if key not in ('readback_verified', 'receipt_sha256')}
    assert digest(proof) == original['receipt_sha256']
    plan = read(SOURCE / 'registration.json')['plan']
    assert digest(plan) == original['plan_sha256']
    repo = archive()
    preflight = repo.preflight(plan, 'sandbox-admin')
    repo.start({'run_id': RUN, 'preflight_id': preflight['preflight_id'], 'decision': 'independent_replication',
                'reason': '隔离中心只导入已验证档案的原始字节，用于工程演练，不执行模型'}, 'sandbox-admin')
    entries = original['artifacts']
    for item in entries:
        path = SOURCE / item['name']
        assert file_sha(path) == item['sha256']
        assert upload(repo, path.read_bytes()) == item['sha256']
    manifest = {'status': 'completed', 'summary': '已核验档案的隔离演练副本', 'artifacts': entries}
    revision = repo.finalize(RUN, manifest, 'sandbox-admin')
    receipt = repo.receipt(RUN)
    assert receipt['archive_state'] == 'server_verified' and receipt['readback_verified']
    return original, receipt, revision


def task_path(task):
    return '/tasks/' + task['task_id']


def seat(client, token, role, label):
    return api(client, 'POST', '/seats', 201, token=token, doc={'label': label, 'role': role})['seat_id']


def claim(client, path, token, who, status=200):
    return api(client, 'POST', path + '/claim', status, token=token, doc={'seat_id': who})


def complete(client, path, token, who, lease_id, *, value=0, status='done', code=200):
    return api(client, 'POST', path + '/complete', code, token=token,
               doc={'seat_id': who, 'lease_id': lease_id, 'status': status, 'result': {'value': value}})


def create(client, title, phase='closed', **fields):
    return api(client, 'POST', '/tasks', 201, admin=True,
               doc={'kind': 'analysis', 'title': title, 'contract': CONTRACT, 'phase': phase, **fields})


def closed_rehearsal(client, planner, analyst, other, red):
    original, imported, revision = archive_source()
    ref = imported['receipt_sha256']
    records = read(SOURCE / 'case_results.json')
    change = lambda row: row['layers']['B39']['field_minus_museum']['P_BF16']
    positive = next(row for row in records if change(row) > 0)
    negative = next(row for row in records if change(row) < 0)
    case_id = 'family:' + positive['family_id']
    rule = {'run_id': RUN, 'receipt_sha': ref, 'case_id': case_id, 'field': 'layers.B39.field.P_BF16',
            'subtract_field': 'layers.B39.museum.P_BF16', 'operation': 'difference', 'tolerance': 1e-12}
    card = {'kind': 'analysis', 'title': '闭门归档复算', 'phase': 'closed',
            'contract': {**CONTRACT, 'archive_runs': [RUN], 'archive_recompute': rule}}
    preflight = api(client, 'POST', '/tasks/preflight', admin=True,
                    doc={'tasks': [card, card, dict(card, contract={})]})
    assert [row['ok'] for row in preflight['results']] == [True, False, False]
    assert api(client, 'GET', '/tasks', admin=True)['tasks'] == []
    planner.run()
    handoff = Path(planner.args.handoff_dir) / 'plan_response.json'
    handoff.write_text(json.dumps({'schema': 'fleet_plan_response.v1', 'tasks': [card]}), encoding='utf-8')
    planner.run()
    task, = api(client, 'GET', '/tasks', admin=True)['tasks']
    assert task['created_by'] == planner.seat_id and task['contract_id'] == preflight['results'][0]['contract_id']
    path = task_path(task)
    api(client, 'POST', path + '/archive', admin=True, doc={'run_id': RUN, 'receipt_sha': ref, 'case_id': case_id})
    prerequisite = create(client, '依赖前序归档复算', depends_on=[task['task_id']])
    worker, replay = seat(client, analyst, 'analyst', '原始复算'), seat(client, other, 'analyst', '独立复算')
    adversary = seat(client, red, 'redteam', '反例核对')
    claim(client, task_path(prerequisite), other, replay, 409)
    claim(client, path, red, adversary, 403)
    leased = claim(client, path, analyst, worker)
    lease_id = leased['lease_id']
    claim(client, path, other, replay, 409)
    renewed = api(client, 'PUT', path + '/heartbeat', token=analyst, doc={'seat_id': worker, 'lease_id': lease_id})
    assert renewed['lease_until'] > leased['lease_until']
    material = api(client, 'GET', path + '/input?seat_id=' + worker, token=analyst)['input']
    a, b = material['values']
    computed = a - b
    assert computed == change(positive)
    primary = complete(client, path, analyst, worker, lease_id, value=computed)
    assert complete(client, path, analyst, worker, lease_id, value=computed) == primary
    complete(client, path, analyst, worker, lease_id, value=computed+1, code=409)
    api(client, 'POST', path + '/recompute', 409, token=analyst, doc={'seat_id': worker, 'value': computed})
    second = api(client, 'GET', path + '/input?seat_id=' + replay, token=other)['input']['values']
    replication = api(client, 'POST', path + '/recompute', 201, token=other,
                      doc={'seat_id': replay, 'value': second[0] + -second[1]})
    api(client, 'POST', path + '/recompute', 409, token=other, doc={'seat_id': replay, 'value': computed})
    done = api(client, 'GET', path, admin=True)
    assert done['result']['verdict']['verdict'] == 'passed'
    assert done['recomputations'][0]['matches_archive'] and done['recomputations'][0]['matches_original']
    assert done['submission_receipt']['receipt_id'] == primary['receipt_id']
    assert done['submission_receipt']['replays'] == 1

    dependency_path = task_path(prerequisite)
    timed_out = claim(client, dependency_path, other, replay)
    assert fleet.store().expire_tasks(timed_out['lease_until'] + 1) == 1
    latest = claim(client, dependency_path, other, replay)
    complete(client, dependency_path, other, replay, timed_out['lease_id'], code=409)
    failed = complete(client, dependency_path, other, replay, latest['lease_id'], status='failed')
    failure_history = api(client, 'GET', dependency_path, admin=True)['attempts']
    assert [row['outcome'] for row in failure_history] == ['expired', 'failed']

    target_id = done['result']['claim_id']
    neg_case = 'family:' + negative['family_id']
    evidence = {'schema': 'fleet_counterexample.v1', 'target_claim': target_id, 'contract_id': task['contract_id'],
                'case_id': neg_case, 'criterion': CONTRACT['fail_criteria'],
                'measurements': {'stored_delta': change(negative)}}
    content = json.dumps(evidence, ensure_ascii=False).encode('utf-8')
    repo = archive()
    attached = {'name': 'closed-rehearsal-counterexample.json', 'role': 'evidence', 'retention': 'core',
                'availability': 'uploaded', 'size': len(content), 'sha256': upload(repo, content)}
    repo.finalize(RUN, dict(revision['final'], artifacts=[*revision['final']['artifacts'], attached]),
                  'sandbox-admin', parent_sha=imported['manifest_sha256'])
    counterexample = {'run_id': RUN, 'receipt_sha': repo.receipt(RUN)['receipt_sha256'],
                      'artifact': attached['name'], 'case_id': neg_case}
    redtask = create(client, '验证已有档案中的负例', kind='redteam', contract={**CONTRACT, 'target_claim': target_id})
    redpath = task_path(redtask)
    claim(client, redpath, analyst, worker, 403)
    red_lease = claim(client, redpath, red, adversary)['lease_id']
    refutation = {'schema': 'refutation.v2', 'target_claim': target_id,
                  'counterexample': '归档显示一组跨句式差为负', 'evidence': counterexample}
    api(client, 'POST', redpath + '/complete', token=red, doc={
        'seat_id': adversary, 'lease_id': red_lease, 'status': 'done', 'result': {'refutation': refutation}})
    ref_id = api(client, 'GET', redpath, admin=True)['result']['claim_id']
    api(client, 'POST', '/claims/' + ref_id + '/adjudicate', admin=True,
        doc={'decision': 'accepted', 'note': '已核对候选反例与冻结判据'})
    assert api(client, 'GET', '/claims/' + target_id, admin=True)['disputed_by'] == ref_id

    api(client, 'PUT', path + '/publication', admin=True, doc=CARD)
    api(client, 'PUT', path + '/participation', admin=True, doc={'enabled': True})
    draft = {'schema': 'fleet_public_registry.v1', 'version': 'closed-drill-1',
             'project': {'strategy': '只读演练摘要'}, 'bounded_rejected': []}
    preview = api(client, 'POST', '/registry/preflight', admin=True, doc=draft)
    api(client, 'POST', '/registry/preflight', 422, admin=True, doc=dict(draft, private_contract=CONTRACT))
    assert api(client, 'GET', '/registry')['available'] is False
    api(client, 'PUT', '/registry', 409, admin=True, doc={'snapshot': draft, 'expected_sha': '0'*64})
    api(client, 'PUT', '/registry', admin=True,
        doc={'snapshot': draft, 'expected_sha': preview['sha'], 'previous_sha': preview['previous_sha']})
    assert api(client, 'GET', '/registry')['project']['strategy'] == '只读演练摘要'
    public = api(client, 'GET', path)
    assert set(public) <= (set(CARD) | {'task_id', 'kind', 'status', 'contract_id', 'result', 'limits'})
    for route in ['/events', '/tasks', '/live/state']:
        visible = json.dumps(api(client, 'GET', route), ensure_ascii=False)
        assert case_id not in visible and ref not in visible and primary['receipt_id'] not in visible
    return {'source_receipt': original['receipt_sha256'], 'sandbox_receipt': ref,
            'archive_objects_rehashed': len(original['artifacts']), 'renewed': True,
            'submission_receipt': primary['receipt_id'], 'independent_receipt': replication['receipt_id'],
            'duplicate_returned_original': True, 'failed_receipt': failed['receipt_id'],
            'timeout_history': [row['outcome'] for row in failure_history], 'adjudicated_refutation': ref_id,
            'public_snapshot_sha': preview['sha']}, card, target_id, counterexample


def invited_rehearsal(client, database, card, target_id, counterexample, untrusted):
    admin_password = secrets.token_urlsafe(24)
    accounts.create_user(database, 'sandbox-admin', admin_password)
    users = []
    for username in ('invited-analyst', 'different-account', 'invited-redteam'):
        password = secrets.token_urlsafe(24)
        user = accounts.create_user(database, username, password, by_admin=True)
        login = call(client, 'POST', '/api/auth/login', doc={'username': username, 'password': password})
        users.append((user['user_id'], {'Authorization': 'Bearer ' + login['token']}))
    (account, session), (_, wrong), (red_account, red_session) = users
    invitation = api(client, 'POST', '/invitations', 201, admin=True,
                     doc={'account': account, 'role': 'analyst', 'seat_quota': 2, 'lease_quota': 1})
    redeem = {'code': invitation['code']}
    api(client, 'POST', '/invitations/redeem', 403, headers=session, doc=redeem)
    os.environ['AI2050_FLEET_EXTERNAL_PARTICIPATION'] = '1'
    try:
        api(client, 'POST', '/seats', 403, token=untrusted, doc={'label': 'raw node', 'role': 'analyst'})
        api(client, 'POST', '/invitations/redeem', 401, doc=redeem)
        api(client, 'POST', '/invitations/redeem', 403, headers=wrong, doc=redeem)
        token = api(client, 'POST', '/invitations/redeem', headers=session, doc=redeem)['node_token']
        api(client, 'POST', '/invitations/redeem', 403, headers=session, doc=redeem)
        api(client, 'POST', '/seats', 403, token=token, doc={'label': 'planner', 'role': 'planner'})
        first = seat(client, token, 'analyst', '受邀分析一')
        second = seat(client, token, 'analyst', '受邀分析二')
        api(client, 'POST', '/seats', 429, token=token, doc={'label': 'over-quota', 'role': 'analyst'})
        task_a = create(client, '受邀复算的任务 A', contract=card['contract'], phase='invited')
        task_b = create(client, '受邀复算的任务 B', contract=card['contract'], phase='invited')
        for task in (task_a, task_b):
            path = task_path(task)
            api(client, 'PUT', path + '/publication', admin=True, doc=CARD)
            claim(client, path, token, first, 404)
            rule = task['contract']['archive_recompute']
            api(client, 'POST', path + '/archive', admin=True,
                doc={key: rule[key] for key in ('case_id', 'receipt_sha', 'run_id')})
            api(client, 'PUT', path + '/participation', admin=True, doc={'enabled': True})
        plain = create(client, '普通分析不能开放', phase='invited')
        api(client, 'PUT', task_path(plain) + '/publication', admin=True, doc=CARD)
        api(client, 'PUT', task_path(plain) + '/participation', 422, admin=True, doc={'enabled': True})

        red_invite = api(client, 'POST', '/invitations', 201, admin=True, doc={'account': red_account, 'role': 'redteam'})
        red_token = api(client, 'POST', '/invitations/redeem', headers=red_session,
                        doc={'code': red_invite['code']})['node_token']
        red = seat(client, red_token, 'redteam', '受邀红队')
        path_a, path_b = task_path(task_a), task_path(task_b)
        claim(client, path_a, red_token, red, 403)
        redtask = create(client, '受邀核对已附档反例', phase='invited', kind='redteam',
                         contract={**CONTRACT, 'target_claim': target_id})
        redpath = task_path(redtask)
        api(client, 'PUT', redpath + '/publication', admin=True, doc=CARD)
        api(client, 'PUT', redpath + '/participation', admin=True,
            doc={'enabled': True, 'counterexamples': [counterexample]})
        claim(client, redpath, token, first, 403)
        red_id = claim(client, redpath, red_token, red)['lease_id']
        evidence = api(client, 'GET', redpath + '/input?seat_id=' + red, token=red_token)['input']
        red_result = {'seat_id': red, 'lease_id': red_id, 'status': 'done', 'result': {'refutation': {
            'schema': 'refutation.v2', 'target_claim': target_id, 'counterexample': '已检查范围内的负值',
            'evidence': evidence['counterexamples'][0]}}}
        api(client, 'POST', redpath + '/complete', token=red_token, doc=red_result)
        assert api(client, 'GET', redpath, admin=True)['result']['verdict']['verdict'] == 'counterexample_for_review'

        # Isolated permission fixture. Nothing about these fabricated values is a scientific result.
        box = {'schema': 'heldout_set.v2', 'heldout_set': 'HS-INVITED-AUTH', 'method': 'detect',
               'model': 'engineering-fixture', 'unit': {'layer': 2, 'neuron': 1, 'pole': 'pos'},
               'readout_layer': 2, 'discovery_families': ['discovery-fixture'],
               'feature_sources': {'signal': {'kind': 'upstream', 'layer': 1}},
               'items': [{'item_id': f'fixture-{k}', 'family_id': f'family-{k}', 'text': f'SEALED FIXTURE {k}',
                          'features': {'signal': 5-k}} for k in range(10)],
               'truth': {f'fixture-{k}': k < 5 for k in range(10)}, 'baselines': {'random': 0.5},
               'pass_rule': {'min_score': 0.7, 'margin': 0.05, 'min_coverage': 1},
               'max_submissions': 4, 'max_per_node': 1}
        api(client, 'POST', '/heldout', 201, admin=True, doc=box)
        held = create(client, '受邀锁箱权限验收', phase='invited', kind='interpretation',
                      contract={**CONTRACT, 'heldout_set': box['heldout_set']})
        heldpath = task_path(held)
        api(client, 'PUT', heldpath + '/publication', admin=True, doc=CARD)
        api(client, 'PUT', heldpath + '/participation', admin=True, doc={'enabled': True})
        held_id = claim(client, heldpath, token, first)['lease_id']
        safe_input = api(client, 'GET', heldpath + '/input?seat_id=' + first, token=token)['input']
        assert safe_input == {'method': 'detect', 'features': ['signal']}
        held_response = api(client, 'POST', heldpath + '/complete', token=token,
                            doc={'seat_id': first, 'lease_id': held_id, 'status': 'done', 'result': {'test': {
                                'schema': 'interpretation_test.v2', 'explanation': '权限测试',
                                'program': {'kind': 'linear', 'weights': {'signal': 1}, 'bias': 0}}}})
        assert set(held_response) == {'task_id', 'status', 'receipt', 'receipt_id'}
        lease_id = claim(client, path_a, token, first)['lease_id']
        with patch.dict(fleet.F.RATES, {'claim': (1, 60), 'submit': (1, 60)}):
            for detail_path, body in ((path_b + '/claim', {'seat_id': second}),
                                      (path_a + '/complete', {'seat_id': first, 'lease_id': lease_id, 'status': 'done'})):
                for _ in range(3):
                    declined = client.post('/api/fleet' + detail_path, headers={'X-Node-Token': token}, json=body)
                    if declined.status_code == 429 and 'Retry-After' in declined.headers:
                        break
                else:
                    raise AssertionError(f'缺少速率限制回执 {detail_path}')
        api(client, 'PUT', path_a + '/heartbeat', 409, token=token, doc={'seat_id': first})
        claim(client, path_b, token, second, 429)
        opened = {row['task_id']: row['eligible'] for row in api(client, 'GET', '/open')['tasks']}
        assert opened[task_b['task_id']] and not opened[plain['task_id']]
        approved_input = api(client, 'GET', path_a + '/input?seat_id=' + first, token=token)['input']
        assert set(approved_input) == {'values', 'operation'}
        a, b = approved_input['values']
        complete(client, path_a, token, first, lease_id, value=a-b)
        claim(client, path_b, token, second)
        api(client, 'POST', '/invitations/' + invitation['invite_id'] + '/revoke', admin=True)
        api(client, 'GET', path_b + '/input?seat_id=' + second, 401, token=token)
        recovered = api(client, 'GET', path_b, admin=True)
        assert recovered['status'] == 'open' and recovered['attempts'][0]['outcome'] == 'revoked'
        limits = fleet.F.RATES['seats'][0]
        attempts = [client.post('/api/fleet/seats', headers={'X-Node-Token': red_token},
                                json={'label': 'rate-test', 'role': 'redteam'}) for _ in range(limits+1)]
        assert attempts[-1].status_code == 429 and 'Retry-After' in attempts[-1].headers
        return {'account_binding': True, 'one_time_code': True, 'seat_quota': True, 'lease_quota': True,
                'registration_claim_submit_rate_limited': True, 'role_matrix': True, 'revocation_reopened_lease': True,
                'anonymous_node_denied': True, 'reviewed_packet_only': True,
                'redteam_review_path': True, 'lockbox_input_without_truth': True}
    finally:
        os.environ['AI2050_FLEET_EXTERNAL_PARTICIPATION'] = '0'


def pressure(client, actors, concurrency, sequence):
    shared = create(client, f'并发争抢 {sequence}/{concurrency}', phase='concurrency')
    independent = [create(client, f'并发独占 {sequence}/{concurrency}/{i}', phase='concurrency')
                   for i in range(concurrency)]
    durations = []

    def submit(index, job):
        token, ident = actors[index]
        path = '/api/fleet' + task_path(job)
        start = time.perf_counter()
        response = client.post(path + '/claim', headers={'X-Node-Token': token}, json={'seat_id': ident})
        if response.status_code == 200:
            complete(client, task_path(job), token, ident, response.json()['lease_id'])
        return response.status_code, (time.perf_counter() - start) * 1000

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        shared_batch = [pool.submit(submit, i, shared) for i in range(concurrency)]
        shared_codes = Counter()
        for future in shared_batch:
            code, elapsed = future.result()
            shared_codes[code] += 1
            durations.append(elapsed)
        own_batch = [pool.submit(submit, i, task) for i, task in enumerate(independent)]
        for future in own_batch:
            code, elapsed = future.result()
            assert code == 200
            durations.append(elapsed)
    assert shared_codes == {200: 1, 409: concurrency-1} or (concurrency == 1 and shared_codes == {200: 1})
    return {'concurrency': concurrency, 'distinct_tasks_completed': concurrency,
            'contended_responses': dict(shared_codes), 'max_ms': round(max(durations), 3),
            'p95_ms': round(sorted(durations)[(len(durations)*95+99)//100-1], 3)}


def sqlite_wait_probe(client, db_path):
    lock = sqlite3.connect(db_path)
    try:
        lock.execute('BEGIN IMMEDIATE')
        started = threading.Event()

        def try_write():
            started.set()
            create(client, '隔离 SQLite 写锁核验', phase='monitoring')

        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(try_write)
            try:
                assert started.wait(timeout=2), '写请求未启动'
                time.sleep(0.2)
                assert not pending.done(), '请求未等待 SQLite 写锁'
            finally:
                lock.rollback()
            pending.result(timeout=5)
    finally:
        lock.close()
    wait_ms = api(client, 'GET', '/operations', admin=True)['sqlite_begin_wait']['max_ms']
    assert wait_ms >= 50, '未观察到外部连接持有的 SQLite 锁等待'
    return round(wait_ms, 3)


def run(work, soak_seconds):
    os.environ.update(AI2050_DIST_DIR=str(work / 'center'), AI2050_FLEET_DB=str(work / 'fleet.sqlite3'),
                      AI2050_FLEET_DIST_DB=str(work / 'center/dist.sqlite3'), AI2050_FLEET_EXTERNAL_PARTICIPATION='0',
                      AI2050_DIST_ADMIN_TOKEN=secrets.token_urlsafe(28), AI2050_DIST_NEWS_OFFLINE='1')
    ADMIN['X-Admin-Token'] = os.environ['AI2050_DIST_ADMIN_TOKEN']
    from deploy import distributed_service

    connections = set()
    open_db = distributed_service._db

    def tracked_db():
        db = open_db()
        connections.add(db)
        return db

    distributed_service._db = tracked_db
    app = FastAPI()
    app.include_router(distributed_service.router)
    app.include_router(fleet.router)
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=0, lifespan='off', log_level='warning'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        end = time.monotonic() + 20
        while not server.started:
            assert thread.is_alive() and time.monotonic() < end, '隔离中心启动失败'
            time.sleep(0.05)
        origin = f'http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}'
        with httpx.Client(base_url=origin, timeout=20, trust_env=False) as client:
            def node(label):
                return call(client, 'POST', '/api/nodes/register', 201, doc={'name': label})

            identities = [node('sandbox-' + str(i)) for i in range(29)]
            registered_limit = distributed_service.NODE_REGISTER_PER_MINUTE
            try:
                distributed_service.NODE_REGISTER_PER_MINUTE = 1
                for _ in range(2):
                    rejected = client.post('/api/nodes/register', json={'name': 'registration-quota'})
                assert rejected.status_code == 429 and 'Retry-After' in rejected.headers
            finally:
                distributed_service.NODE_REGISTER_PER_MINUTE = registered_limit
            trusted = identities[:-1]
            os.environ['AI2050_FLEET_TRUSTED_NODES'] = ','.join(item['node_id'] for item in trusted)
            planner_dir, handoff = work / 'planner', work / 'handoff'
            planner = Planner(argparse.Namespace(server=origin, data_dir=str(planner_dir), label='closed-planner',
                              provider='file-handoff', model='', prompt_version='fleet_planner.v1', handoff_dir=str(handoff),
                              handoff_wait=0, registry=str(work / 'registry-readonly'), llm_url='', max_tasks=4,
                              dry_run=False, interval=0, once=True))
            (planner_dir / 'node_credentials.json').write_text(json.dumps(dict(trusted[0], server=origin)), encoding='utf-8')
            handoff.mkdir()
            print('P0 1/3 导入已核验档案并开始闭门演练', flush=True)
            closed, card, target_id, counterexample = closed_rehearsal(
                client, planner, *(item['node_token'] for item in trusted[1:4]))
            print('P1 2/3 验证真实账户、邀请、配额和撤销', flush=True)
            invited = invited_rehearsal(client, distributed_service._db(), card, target_id, counterexample,
                                       identities[-1]['node_token'])
            invited['node_registration_rate_limited'] = True
            print('P2 3/3 验证并发争抢、独立任务与监控', flush=True)
            actors = [(item['node_token'], seat(client, item['node_token'], 'analyst', f'pressure-{index}'))
                      for index, item in enumerate(trusted[4:])]
            load = [pressure(client, actors, count, i) for i, count in enumerate((1, 8, 24, 24))]
            started = time.monotonic()
            while time.monotonic() - started < soak_seconds:
                load.append(pressure(client, actors, 24, len(load)))
                elapsed = time.monotonic() - started
                print(f'P2 持续演练 {elapsed:.1f}/{soak_seconds}s，已完成 {len(load)} 轮', flush=True)
                # Four warm-up waves can use eight submissions per account. Up to six
                # further waves at two submissions per account fit the same rate window.
                time.sleep(min(10, max(0, soak_seconds - elapsed)))
            elapsed = time.monotonic() - started
            metrics = api(client, 'GET', '/operations', admin=True)
            api(client, 'GET', '/operations', 401)
            assert metrics['duplicate_claims'] >= 54 and metrics['duplicate_submissions'] >= 1
            assert metrics['sqlite_begin_wait']['samples'] and metrics['lease_outcomes']['expired'] == 1
            assert metrics['lease_outcomes']['failed'] == 1 and metrics['lease_outcomes']['revoked'] == 1
            observed_wait_ms = sqlite_wait_probe(client, work / 'fleet.sqlite3')
            return {'pass': True, 'environment': 'single-process local SQLite', 'p0': closed, 'p1': invited,
                    'p2': load, 'soak_seconds': round(elapsed, 3), 'admin_metrics': metrics,
                    'sqlite_induced_wait_ms': observed_wait_ms}
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()
        fleet.set_store(None)
        for db in connections | {distributed_service._conn}:
            if db is not None:
                db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--soak-seconds', type=int, default=0, choices=range(0, 3601), metavar='0..3600')
    args = parser.parse_args()
    scratch = checked_dir(ROOT / 'tests/gpt5_temp', 128 * 1024**2, operation='参与层演练临时目录')
    result = check_write(ROOT / 'tests/gpt5/result/fleet_closed_rehearsal.json', 1 * 1024**2, operation='参与层演练结果')
    with tempfile.TemporaryDirectory(prefix='fleet-closed-', dir=scratch) as name:
        report = run(Path(name), args.soak_seconds)
        report['completed_at'] = datetime.now().astimezone().isoformat(timespec='minutes')
        result.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'P0–P2 验收成功，结果 {result}', flush=True)


if __name__ == '__main__':
    main()

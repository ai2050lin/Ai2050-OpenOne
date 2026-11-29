"""Isolated engineering acceptance using two already archived Qwen3-14B cases."""

from __future__ import annotations

import hashlib
import base64
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy import storage_policy
from shared.dist_protocol.test_archive import digest, file_sha


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def encoded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')


def read_first(path):
    with path.open(encoding='utf-8') as reader:
        return json.loads(next(reader))


def measured_case(folder, goodfire):
    row = read_first(folder / 'case_results.jsonl')
    if goodfire:
        assert row['split'] == 'discovery'
        with np.load(folder / 'discovery-fields.npz', allow_pickle=False) as data:
            assert str(data['ids'][row['row']]) == row['case_id']
            indices = row['top_units'][:8]
            bits = data['a'][row['row'], indices]
        position, layer, part, label = row['position'], 39, 'mlp', '激活 A（原生 BF16）'
        missing = ['这是开放发现题的 B39 读数。此处缺独立复验和该组的原生因果试验。']
        source_names = ['discovery-fields.npz']
    else:
        with (folder / 'case_results.jsonl').open(encoding='utf-8') as reader:
            row = next(row for line in reader if (row := json.loads(line)).get('condition') == 'color')
        with (folder / 'sites.jsonl').open(encoding='utf-8') as reader:
            site = next(site for line in reader if (site := json.loads(line))['case'] == row['case_id']
                        and site['early_arm'] == 'native' and site['layer'] == 26 and site.get('field_row', -1) >= 0)
        assert site['case'] == row['case_id'] and site['position'] == row['answer_position']
        with np.load(folder / 'reflected-endpoints.npz', allow_pickle=False) as data:
            indices = list(range(8))
            bits = data['endpoints'][site['field_row'], indices]
        position, layer, part, label = site['position'], site['layer'], 'residual', '反号控制实际残差（BF16）'
        missing = ['只保存所列坐标。整条晚读取路径和早写 × 晚读的原生联合干预缺测。']
        source_names = ['sites.jsonl', 'reflected-endpoints.npz']
    assert len(row['input_ids']) > position
    if goodfire:
        assert row['input_token'] == row['input_ids'][position]
    floats = (bits.astype(np.uint32) << 16).view(np.float32)
    points = [{'position': position, 'token_id': row['input_ids'][position], 'layer': layer, 'index': index,
               'part': part, 'measure': label, 'value': float(value)} for index, value in zip(indices, floats)]
    assert points
    return row, points, missing, source_names


def upload_artifact(client, name, role, raw):
    sha = hashlib.sha256(raw).hexdigest()
    uploaded = post(client, '/api/test-archive/uploads', {'size': len(raw), 'sha256': sha})
    if not uploaded['available']:
        uid = uploaded['upload_id']
        response = client.put(f'/api/test-archive/uploads/{uid}?offset=0', content=raw,
                              headers=ADMIN | {'Content-Type': 'application/octet-stream'})
        assert response.is_success, response.text
        post(client, f'/api/test-archive/uploads/{uid}/finish', {})
    return dict(name=name, role=role, sha256=sha, size=len(raw), availability='uploaded', retention='core')


def ingest_case(client, folder, goodfire):
    old = read_json(folder / 'server-receipt.json')
    manifest = {entry['name']: entry for entry in old['artifacts']}
    essential = ['test.py', 'protocol.json', 'case_results.jsonl', 'conclusion.json', 'output.log', 'preflight.json']
    required = essential + (['discovery-fields.npz'] if goodfire else ['sites.jsonl', 'reflected-endpoints.npz'])
    for name in required:
        assert file_sha(folder / name) == manifest[name]['sha256'], name
    row, points, missing, native_names = measured_case(folder, goodfire)
    plan = read_json(folder / 'protocol.json')
    assert digest(plan) == old['plan_sha256']
    preflight = post(client, '/api/test-archive/preflight', plan)
    run_id = old['run_id']
    reason = '隔离环境复用一条已开放历史原题及原生读数，工程验收，无新模型执行。'
    post(client, '/api/test-archive/runs', {'run_id': run_id, 'preflight_id': preflight['preflight_id'],
                                           'decision': 'recapture', 'reason': reason})
    replay = {'schema': 'fleet_case_replay.v1', 'case_id': row['case_id'], 'token_ids': row['input_ids'],
              'points': points, 'missing': missing}
    items = {'test.py': ('script', (folder / 'test.py').read_bytes()),
             'protocol.json': ('protocol', (folder / 'protocol.json').read_bytes()),
             'question.jsonl': ('questions', encoded({k: row[k] for k in ('case_id', 'prompt', 'input_ids')}) + b'\n'),
             'case_results.jsonl': ('case_results', encoded(row) + b'\n'),
             'conclusion.json': ('results', (folder / 'conclusion.json').read_bytes()),
             'output.log': ('log', (folder / 'output.log').read_bytes()),
             'origin.json': ('reproducibility', encoded({'engineering_only': True, 'original_receipt': old,
                                                       'source_artifacts': native_names, 'reason': reason})),
             'case-replay.json': ('derived', encoded(replay))}
    entries = [upload_artifact(client, name, role, raw) for name, (role, raw) in items.items()]
    post(client, f'/api/test-archive/runs/{run_id}/finalize',
         {'summary': reason, 'status': 'completed', 'artifacts': entries})
    receipt = client.get(f'/api/test-archive/runs/{run_id}/receipt', headers=ADMIN).json()
    assert receipt['readback_verified'] and receipt['archive_state'] == 'server_verified'
    return row, points, receipt, old


ADMIN_TOKEN = 'local-fleet-engineering-acceptance'
ADMIN = {'X-Admin-Token': ADMIN_TOKEN}


def post(client, path, body, headers=ADMIN):
    response = client.post(path, json=body, headers=headers)
    assert response.is_success, (path, response.status_code, response.text)
    return response.json()


def verify_card(client, browser_dir, name, member):
    goodfire = name == 'colour_word_communities_v1'
    row, points, receipt, old = ingest_case(client, ROOT / 'tests/gpt5/result' / name, goodfire)
    title = 'Goodfire · B39 候选组原值复核' if goodfire else '无档案颜色 · 早写与晚读剂量原值复核'
    contract = {'hypothesis': '提供的原值和 token 与同一原题归档一致', 'prediction': '逐点对应且复算一致',
                'pass_criteria': '回执匹配，且回放中的每个数值和原始 BF16 端点一致',
                'fail_criteria': '原题、token 或原生数值不同', 'claim_scope': 'engineering',
                'archive_runs': [receipt['run_id']]}
    task = post(client, '/api/fleet/tasks', {'title': title, 'kind': 'analysis', 'contract': contract,
                                           'spec': {'novelty': '首次经过参与层对接原题归档和 3D。'}})
    url = '/api/fleet/tasks/' + task['task_id']
    evidence = {'run_id': receipt['run_id'], 'receipt_sha': receipt['receipt_sha256'],
                'case_id': row['case_id'], 'replay_name': 'case-replay.json'}
    assert client.get(url).status_code == 404
    assert client.post(url + '/archive', json=dict(evidence, receipt_sha='0' * 64), headers=ADMIN).status_code == 409
    linked = post(client, url + '/archive', evidence)['evidence'][0]
    assert client.get(linked['replay_url']).status_code == 401
    post(client, url + '/claim', {'seat_id': member['seat_id']}, member['headers'])
    completion = post(client, url + '/complete', {'seat_id': member['seat_id'], 'status': 'done'}, member['headers'])
    assert set(completion) == {'task_id', 'status', 'receipt'}
    task = client.get(url, headers=ADMIN).json()
    result = task['result']
    claim_id = result['claim_id']
    assert claim_id
    claim_url = '/api/fleet/claims/' + claim_id
    assert client.get(claim_url).status_code == 401
    decision = post(client, claim_url + '/adjudicate', {'decision': 'accepted', 'note': '仅验收历史原值和回放链路。'})
    assert decision['status'] == 'accepted' and decision['evidence_sha'] == linked['receipt_sha']
    replay = client.get(linked['replay_url'], headers=ADMIN)
    assert replay.is_success, replay.text
    export = browser_dir / f'{name}.html'
    export.write_text(replay.text, encoding='utf-8')
    return {'card': title, 'task_id': task['task_id'], 'claim_id': claim_id, 'case_id': row['case_id'],
            'origin_run': old['run_id'], 'origin_receipt': old['receipt_sha256'], 'replay': export.name,
            'token_count': len(row['input_ids']), 'raw_points': points, 'replay_url': linked['replay_url'],
            'archive_status': receipt['archive_state'], 'conclusion': decision['adjudication_note']}


def verify_work_unit(client, center, scratch, headers, review_card):
    registry = scratch / 'registry-fixture'
    (registry / 'registry').mkdir(parents=True)
    center._RESEARCH_OS = registry
    canonical = {'campaign_id': 'CP-TEST', 'work_package_id': 'WP-TEST', 'puzzle_ids': ['PZ-TEST'],
                 'scope': {'models': ['fixture'], 'precision': ['bf16']}, 'budget': {'max_gpu_hours': 1}}
    path = registry / 'contract.json'
    path.write_bytes(encoded(canonical))
    sha = file_sha(path)
    indexes = {'contracts': [{'id': 'RC-TEST', 'status': 'ready', 'run_ready': True, 'contract_sha256': sha,
                              'path': 'contract.json', 'campaign_id': 'CP-TEST'}],
               'puzzles': [{'id': 'PZ-TEST'}], 'campaigns': [{'id': 'CP-TEST', 'puzzle_ids': ['PZ-TEST']}],
               'language_graph_targets': {'targets': []}}
    for key, rows in indexes.items():
        (registry / 'registry' / (key + '.json')).write_bytes(encoded(rows))
    unit = {'schema_version': 'distributed_work_unit.v1', 'tm_id': 'TM-FLEET-SANDBOX', 'contract_id': 'RC-TEST',
            'contract_sha256': sha, 'puzzle_id': 'PZ-TEST', 'case_family_id': 'FAM-TEST', 'split_id': 'discovery',
            'model_id': 'fixture', 'model_snapshot_id': 'fixture-snapshot', 'tokenizer_sha256': '6' * 64,
            'precision': 'bf16', 'capture_tier': 'tier_a', 'seed': 0, 'required_artifacts': ['summary.json'],
            'resource_request': {'gpu_hours': 0.1, 'shard': '0/1'}}
    adapter = {plural: [unit[key]] for plural, key in (
        ('puzzle_ids', 'puzzle_id'), ('case_family_ids', 'case_family_id'), ('split_ids', 'split_id'),
        ('model_ids', 'model_id'), ('model_snapshot_ids', 'model_snapshot_id'), ('tokenizer_sha256s', 'tokenizer_sha256'),
        ('precisions', 'precision'), ('capture_tiers', 'capture_tier'))}
    adapter.update(schema_version='research_adapter.v1', contract_id='RC-TEST', contract_sha256=sha,
                   required_artifacts=['summary.json'])
    bundle = scratch / 'template'
    bundle.mkdir()
    (bundle / 'corpus.json').write_bytes(encoded({'job_kind': 'family_test'}))
    design = 'd' * 64
    db = center._db()
    db.execute('INSERT INTO templates(tm_id,version,design_sha,status,bundle_dir,research_adapter_json) VALUES(?,?,?,?,?,?)',
               (unit['tm_id'], 1, design, 'open', str(bundle), encoded(adapter).decode('utf-8')))
    db.commit()
    gpu = post(client, '/api/fleet/tasks', {'title': '仅验收 Work Unit 协议', 'kind': 'gpu_request',
        'contract': {'hypothesis': '批准和队列记录可交叉核验', 'prediction': '回执归同一队列任务',
                     'pass_criteria': '唯一队列 ID 和结果哈希', 'fail_criteria': '重复入队或回执不匹配'},
        'spec': {'stage': 'pending_original_calibration'}})
    endpoint = '/api/fleet/tasks/' + gpu['task_id']
    assert gpu['status'] == 'proposed' and client.get(endpoint, headers=ADMIN).json()['work_unit'] is None
    blocked = client.post(endpoint + '/approve', json={}, headers=headers)
    assert blocked.status_code == 401
    assert client.post(endpoint + '/approve', json={}, headers=ADMIN).status_code == 422
    supplement = {'review_card_id': review_card, 'expected_contract_id': gpu['contract_id'],
                  'work_unit_assets_reviewed_open': True, 'work_unit': unit}
    def bind(body, auth=ADMIN):
        return client.put(endpoint + '/work-unit', json=body, headers=auth)

    assert bind(supplement, headers).status_code == 401
    assert bind(dict(supplement, expected_contract_id='other')).status_code == 409
    assert bind(dict(supplement, work_unit_assets_reviewed_open=False)).status_code == 422
    assert bind(dict(supplement, work_unit=dict(unit, split_id='lockbox'))).status_code == 422
    assert bind(dict(supplement, work_unit=dict(unit, contract_sha256='7'*64))).status_code == 422
    bound = bind(supplement)
    assert bound.is_success, bound.text
    view = bound.json()
    assert view['status'] == 'proposed' and view['spec'] == gpu['spec'] and view['work_unit'] is None
    assert view['contract_id'] == gpu['contract_id'] and view['contract'] == gpu['contract']
    assert view['work_unit_supplement']['review_card_id'] == review_card
    assert bind(supplement).json()['work_unit_supplement'] == view['work_unit_supplement']
    assert bind(dict(supplement, work_unit=dict(unit, seed=3))).status_code == 409
    assert center._db().execute('SELECT COUNT(*) FROM tasks WHERE work_unit_id IS NOT NULL').fetchone()[0] == 0
    review_url = '/api/fleet/tasks/' + review_card
    assert client.get(review_url).status_code == 404
    assert client.get(review_url, headers=ADMIN).json()['work_unit_supplement']['proposal_id'] == gpu['task_id']
    queued = post(client, endpoint + '/approve', {})['work_unit']
    assert queued['status'] == 'queued' and post(client, endpoint + '/approve', {})['work_unit'] == queued
    guest = post(client, '/api/nodes/register', {'name': '未授权队列节点', 'gpu': ''})
    request = {'tm_id': unit['tm_id'], 'model_id': unit['model_id'], 'model_rev': unit['model_snapshot_id'],
               'tokenizer_sha256': unit['tokenizer_sha256'], 'dtype': unit['precision'], 'seed': 0}
    refused = client.post('/api/tasks/claim', json=request, headers={'X-Node-Token': guest['node_token']})
    assert refused.status_code in (204, 409), refused.text
    lease = post(client, '/api/tasks/claim', request, headers)
    assert lease['task_id'] == queued['queue_task_id'] and lease['work_unit_id'] == queued['work_unit_id']
    from deploy.node_agent import pack_blob
    raw = b'{"engineering_only":true,"marker":"pending-work-unit-private-fixture"}'
    assembly = pack_blob({'summary.json': raw})
    bad_init = {'task_id': lease['task_id'], 'tm_id': unit['tm_id'], 'model_id': unit['model_id'],
                'design_sha': design, 'model_rev': unit['model_snapshot_id'], 'precision': unit['precision'],
                'tokenizer_sha256': unit['tokenizer_sha256'], 'seed': 0, 'kind': 'real',
                'summary': {'eta2_by_factor': {'pending-work-unit-private-fixture': 1}},
                'manifest': [{'path': 'summary.json', 'sha256': hashlib.sha256(raw).hexdigest(), 'size': len(raw)}]}
    assert client.post('/api/results/upload/init', json=dict(bad_init, seed=1), headers=headers).status_code == 422
    assert client.post('/api/results/upload/init', json=dict(bad_init, task_id=''), headers=headers).status_code == 422
    chunk = post(client, '/api/results/upload/init', bad_init, headers)['upload_id']
    post(client, f'/api/results/upload/{chunk}/chunk', {'seq': 0, 'data_b64': base64.b64encode(assembly).decode('ascii')}, headers)
    post(client, f'/api/results/upload/{chunk}/finish', {}, headers)
    result = client.get(endpoint, headers=ADMIN).json()['work_unit']
    assert result['status'] == 'done' and result['audit'] == 'pending' and result['result_sha'] == hashlib.sha256(assembly).hexdigest()
    assert client.get(review_url, headers=ADMIN).json()['work_unit'] == result
    assert client.get(review_url).status_code == 404
    verify_result_visibility(client, center, headers, review_url, unit['tm_id'], result, raw)
    print('Work Unit 验收：批准幂等、未授权节点隔离、快照绑定、待审产物只由管理员验收。', flush=True)


def verify_result_visibility(client, center, node_headers, review_url, template, result, raw):
    import datapack as DP
    from deploy.research_library import library, sync

    sha = result['result_sha']
    marker = 'pending-work-unit-private-fixture'
    old_library = library()
    legacy_copy = old_library.ingest({'kind':'real', 'sha':sha, 'marker':marker}, 'center:'+sha,
                                     kind='distributed_result')['sha256']
    old_dir = Path(center._DATA_DIR) / 'datapack'
    old_dir.mkdir(exist_ok=True)
    (old_dir / 'datapack.meta.json').write_bytes(encoded({'version':'prior'}))
    (old_dir / 'datapack.json.gz').write_bytes(gzip.compress(raw))
    (old_dir / 'extras.json').write_bytes(encoded({'research-library':{'version':'prior'}}))
    (old_dir / 'extra').mkdir(exist_ok=True)
    (old_dir / 'extra/research-library.json.gz').write_bytes(gzip.compress(raw))

    path = '/api/results/' + sha
    account = post(client, '/api/auth/register', {'username':'fixture-reviewer', 'password':'acceptance-only-2026'}, {})
    admin_session = {'Authorization':'Bearer '+account['token']}
    db = center._db()
    db.execute("UPDATE users SET role='member' WHERE user_id=?", (account['user']['user_id'],))
    db.commit()
    for auth in ({}, node_headers, admin_session, {'Authorization':'Bearer invalid-fixture'}):
        denied = client.get(path + '?include_private=true', headers=auth)
        assert denied.status_code == 404, denied.status_code
    db.execute("UPDATE users SET role='admin' WHERE user_id=?", (account['user']['user_id'],))
    db.commit()
    for auth in (ADMIN, admin_session):
        download = client.get(path, headers=auth)
        assert download.status_code == 200, download.text
        assert download.headers['cache-control'] == 'private, no-store'
        assert base64.b64decode(download.json()['files']['summary.json']) == raw
        fact = client.get('/api/fleet/results/' + sha + '/fact', headers=auth).json()
        assert fact['result_present'] and fact['audit_status'] == 'pending'
        units = client.get('/api/research/work-units', headers=auth).json()['work_units']
        assert units[0]['result_sha'] == sha and units[0]['artifacts'][0]['sha256'] == hashlib.sha256(raw).hexdigest()
        private_card = client.get(review_url, headers=auth).json()
        assert private_card['work_unit']['result_sha'] == sha
        assert client.get(private_card['evidence'][0]['replay_url'], headers=auth).is_success

    def verify_anonymous_paths():
        assert client.get(path).status_code == 404
        for url in ('/api/results?tm_id='+template, '/api/agg/'+template, '/api/agg/'+template+'/v1',
                    '/api/audit/queue?status=all', '/api/tasks', '/api/research/work-units', '/api/kits'):
            response = client.get(url)
            assert response.is_success and sha not in response.text and marker not in response.text, url
        assert client.get('/api/export/'+template).status_code == 404
        assert client.get('/api/kits/'+template+'__eta2-decompose/bundle').status_code == 409
        assert client.get('/api/research-library/artifacts/'+legacy_copy).status_code == 404

    verify_anonymous_paths()
    assert client.get('/api/platform/datapack').status_code == 404
    assert client.get('/api/platform/datapack/extra/research-library').status_code == 404

    ordinary = post(client, '/api/templates', {'tm_id':'TM-FIXTURE-PUBLIC', 'name':'public',
                    'dim':'KN', 'corpus':{'items':[]}, 'runner':'# isolated fixture'})
    from deploy.node_agent import pack_blob
    public = b'{"public_fixture":true}'
    blob = pack_blob({'summary.json':public})
    upload = post(client, '/api/results/upload/init', {
        'tm_id':ordinary['tm_id'], 'model_id':'fixture', 'model_rev':'fixture', 'kind':'real',
        'design_sha':ordinary['design_sha'], 'summary':{'eta2_by_factor':{'public_fixture':0.1}},
        'manifest':[{'path':'summary.json', 'sha256':hashlib.sha256(public).hexdigest(), 'size':len(public)}]},
        node_headers)['upload_id']
    post(client, f'/api/results/upload/{upload}/chunk', {'seq':0, 'data_b64':base64.b64encode(blob).decode()}, node_headers)
    public_sha = post(client, f'/api/results/upload/{upload}/finish', {}, node_headers)['sha']
    assert client.get('/api/results/'+public_sha).is_success
    sync()
    DP.build(center._DATA_DIR, 'visibility-fixture', log=lambda *_: None)
    DP.build_extras(center._DATA_DIR, 'visibility-fixture', force=True, log=lambda *_: None)
    main = gzip.decompress(client.get('/api/platform/datapack').content)
    extra = gzip.decompress(client.get('/api/platform/datapack/extra/research-library').content)
    assert public_sha.encode() in main and public_sha.encode() in extra
    for contents in (main, extra):
        assert sha.encode() not in contents and legacy_copy.encode() not in contents and marker.encode() not in contents
    # Execution audit and explicit public card summary do not release native results.
    db.execute('INSERT INTO audits VALUES(?,?,?,?,?,?)', (sha,'passed','fixture','', '[]',time.time()))
    db.commit()
    verify_anonymous_paths()
    print('公开包验收：过期主包与附加包拒绝下载，重建后保留旧公开结果，待审及已审工作单原值均隔离。', flush=True)


def verify_refutation(client, card, member):
    run_id, case_id = card['origin_run'], card['case_id']
    path = ROOT / 'tests/gpt5/result/object_colour_route_reflection_v1/sites.jsonl'
    with path.open(encoding='utf-8') as reader:
        site = next(site for line in reader if (site := json.loads(line))['case'] == case_id and site['layer'] == 39
                    and site['early_arm'] == 'native' and site['panel'] == 'final')
    assert site['state'] != 'witness' and site['certificate']['max_fraction'] < 0.45
    actor = {'seat_id': member['seat_id']}
    contract = {'hypothesis': '该题 B39 原支持集内总能找到合法反号', 'prediction': '实际应有反号见证',
                'pass_criteria': '可翻能量达到 45% 至 55%', 'fail_criteria': '可翻能量上界小于 45%',
                'claim_scope': 'engineering', 'archive_runs': [run_id]}
    task = post(client, '/api/fleet/tasks', {'title': '复核颜色反例的档案绑定', 'kind': 'analysis', 'contract': contract})
    task_url = '/api/fleet/tasks/' + task['task_id']
    run_url = '/api/test-archive/runs/' + run_id
    run = client.get(run_url, headers=ADMIN).json()
    prior = run['receipt']
    post(client, task_url + '/archive', {'run_id': run_id, 'case_id': case_id, 'receipt_sha': prior['receipt_sha256']})
    post(client, task_url + '/claim', actor, member['headers'])
    post(client, task_url + '/complete', actor | {'status': 'done'}, member['headers'])
    target = client.get(task_url, headers=ADMIN).json()['result']['claim_id']
    name = 'verified-counterexample.json'
    obj = {'schema': 'fleet_counterexample.v1', 'target_claim': target, 'contract_id': task['contract_id'],
           'case_id': case_id, 'criterion': contract['fail_criteria'],
           'measurements': {'layer': 39, 'max_fraction': site['certificate']['max_fraction'], 'state': site['state']}}
    item = upload_artifact(client, name, 'evidence', encoded(obj))
    post(client, run_url + '/revisions', {'parent_manifest_sha256': prior['manifest_sha256'],
                                        'final': dict(run['final'], artifacts=prior['artifacts'] + [item])})
    latest = client.get(run_url + '/receipt', headers=ADMIN).json()
    red = post(client, '/api/fleet/tasks', {'title': '带原题产物的反例', 'kind': 'redteam',
                                         'contract': dict(contract, target_claim=target)})
    red_url = '/api/fleet/tasks/' + red['task_id']
    post(client, red_url + '/claim', actor, member['headers'])
    proof = {'schema': 'refutation.v2', 'target_claim': target, 'counterexample': '原档案 B39 反号不可行',
             'evidence': {'run_id': run_id, 'receipt_sha': latest['receipt_sha256'], 'case_id': case_id, 'artifact': name}}
    forged = dict(proof, evidence=dict(proof['evidence'], case_id='unrelated'))
    assert client.post(red_url + '/complete', json=actor | {'status': 'done', 'result': {'refutation': forged}},
                       headers=member['headers']).status_code == 404
    post(client, red_url + '/complete', actor | {'status': 'done', 'result': {'refutation': proof}}, member['headers'])
    candidate = client.get(red_url, headers=ADMIN).json()['result']['claim_id']
    assert not client.get('/api/fleet/claims/' + target, headers=ADMIN).json()['disputed_by']
    post(client, '/api/fleet/claims/' + candidate + '/adjudicate', {'decision': 'accepted', 'note': '限定于历史原题、层和支持集。'})
    assert client.get('/api/fleet/claims/' + target, headers=ADMIN).json()['disputed_by'] == candidate
    print('反例验收：错题引用被拒；同题原始数值反例经核对和裁决后标记争议，旧回执仍可回放。', flush=True)


def verify_staged_publication(client, results):
    folder = ROOT / 'tests/gpt5/result/fleet_work_unit_approval_v1'
    if not (folder / 'public-review.draft.json').is_file():
        return
    for lane, card in zip(('goodfire', 'colour-memory'), results, strict=True):
        draft = read_json(folder / lane / 'public-summary.draft.json')
        endpoint = '/api/fleet/tasks/' + card['task_id']
        blocked = client.put(endpoint + '/publication', json=draft)
        assert blocked.status_code == 401
        approved = client.put(endpoint + '/publication', json=draft, headers=ADMIN)
        assert approved.is_success, approved.text
        response = client.get(endpoint)
        assert response.is_success and all(response.json()[key] == value for key,value in draft.items()), response.text
        assert not {'spec', 'contract', 'evidence', 'work_unit', 'work_unit_supplement'} & response.json().keys()
        assert card['origin_run'] not in response.text and card['case_id'] not in response.text
        assert client.get(card['replay_url']).status_code == 401
    assert len(client.get('/api/fleet/live/state').json()['tasks']) == 2
    print('双卡公开摘要隔离验收：公开字段可读，私有原题、合同、工作单与原值仍受保护。', flush=True)


def verify_lockbox_compiler(scratch):
    from compile_fleet_lockbox_v2 import compile_record
    from shared.dist_protocol.test_archive import digest

    folder = ROOT / 'tests/gpt5/result/fleet_work_unit_approval_v1'
    if not (folder / 'goodfire/archive-plan.draft.json').is_file():
        return
    intake = read_json(folder / 'private-lockbox-inputs/goodfire.intake.json')
    plan = read_json(folder / 'goodfire/archive-plan.draft.json')
    # Artificial numbers only for this isolated compiler test; no Fleet request.
    items = [{'item_id':f'test-{i}','family_id':f'fixture-{i}','text':f'isolated fixture {i}'} for i in range(48)]
    items_file, prereg_file, capture_file = (scratch / name for name in ('items.json', 'prereg.json', 'capture.json'))
    items_file.write_bytes(encoded(items))
    intake['material_file_sha256'] = file_sha(items_file)
    prereg_file.write_bytes(encoded({'heldout_set':'HS-FIXTURE','feature_sources':{'token_length':{'kind':'text'}},
        'baseline_names':['constant'], 'pass_rule':{'min_coverage':1,'min_score':.7,'margin':.05},
        'exposure_audit':{'status':'reviewed','reviewer':'fixture','center_history_sha256':'0'*64,
                          'exposed_family_ids':['known-fixture']}}))
    plan['analysis']['selection'].update(input_sha256=file_sha(items_file), prereg_sha256=file_sha(prereg_file),
                                       unit=intake['unit'], scope='private-lockbox-native-v2')
    capture_file.write_bytes(encoded({'schema':'fleet_native_lockbox_capture.v1','run_id':'RUN-FIXTURE',
        'model_snapshot':intake['model_snapshot'],'tokenizer_sha256':intake['tokenizer_sha256'],'unit':intake['unit'],
        'rows':[{'item_id':row['item_id'],'text_sha256':digest(row['text']),'truth':float(i),
                 'features':{'token_length':4},'baselines':{'constant':0},'gate_passed':True} for i,row in enumerate(items)]}))
    final = {'status':'completed','artifacts':[{'name':'native-lockbox-capture.json','role':'native_field',
             'sha256':file_sha(capture_file),'size':capture_file.stat().st_size,'availability':'uploaded'}]}
    receipt = {'archive_state':'server_verified','run_id':'RUN-FIXTURE','plan_sha256':digest(plan),
               'manifest_sha256':digest(final),'artifacts':final['artifacts'],'missing_core_roles':[]}
    receipt['receipt_sha256'] = digest(receipt)
    run = {'state':'completed','id':'RUN-FIXTURE','plan':plan,'final':final,'receipt':receipt}
    compiled = compile_record(intake, items_file, capture_file, run, prereg_file)
    assert compiled['schema'] == 'heldout_set.v2' and len(compiled['truth']) == 48
    capture_file.write_bytes(capture_file.read_bytes() + b' ')
    try:
        compile_record(intake, items_file, capture_file, run, prereg_file)
    except ValueError as exc:
        assert '未归档' in str(exc)
    else:
        raise AssertionError('capture mutation was accepted')
    print('私有 v2 编译验收：完整家族通过，真值文件哈希不一致时拒绝。', flush=True)


def main():
    scratch_parent = storage_policy.check_write(ROOT / 'tests/gpt5_temp', 900_000_000, operation='参与层本地验收')
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory(prefix='fleet-cards-', dir=scratch_parent) as scratch:
            subprocess.run([sys.executable, '-B', '-u', '-X', 'utf8', __file__, scratch], check=True, timeout=100)
        return
    scratch = Path(sys.argv[1]).resolve(strict=True)
    assert scratch.parent == scratch_parent and scratch.name.startswith('fleet-cards-') and not any(scratch.iterdir())
    os.environ.pop('AI2050_FLEET_EXTERNAL_PARTICIPATION', None)
    os.environ['AI2050_DIST_ADMIN_TOKEN'] = ADMIN_TOKEN
    os.environ['AI2050_DIST_DIR'] = str(scratch / 'center')
    os.environ['AI2050_FLEET_DB'] = str(scratch / 'fleet.sqlite3')
    os.environ['AI2050_FLEET_DIST_DB'] = str(scratch / 'center/dist.sqlite3')
    os.environ['AI2050_SNAPSHOT_DISABLE'] = '1'
    os.environ['AI2050_NATIVE_DIR'] = str(scratch / 'native-fixture')
    os.environ['AI2050_RESEARCH_DIR'] = str(scratch / 'research-fixture')
    from deploy import fleet_service as F, test_archive_service
    from deploy.research_library import services
    D = services()
    sys.modules['distributed_service'] = D
    sys.path.insert(0, str(ROOT / 'deploy'))
    import platform_service
    from deploy import research_library
    assert Path(D._DATA_DIR).resolve().is_relative_to(scratch)
    app = FastAPI()
    for router in (D.router, test_archive_service.router, F.router, F.page_router,
                   platform_service.router, research_library.router):
        app.include_router(router)
    with TestClient(app) as client:
        node = post(client, '/api/nodes/register', {'name': '本地验收', 'gpu': ''})
        headers = {'X-Node-Token': node['node_token']}
        assert client.post('/api/fleet/seats', json={'label': '访客', 'role': 'analyst'}, headers=headers).status_code == 403
        os.environ['AI2050_FLEET_TRUSTED_NODES'] = node['node_id']
        seat = post(client, '/api/fleet/seats', {'label': '本地复核', 'role': 'analyst'}, headers)
        results = [verify_card(client, scratch, name, dict(seat, headers=headers)) for name in
                   ('colour_word_communities_v1', 'object_colour_route_reflection_v1')]
        assert client.get('/api/fleet/live/state').json()['tasks'] == []
        review = client.get('/api/fleet/live/review', headers=ADMIN).json()
        assert len(review['tasks']) == len(review['frontier']) == 2
        (scratch / 'cards.json').write_bytes(encoded(results))
        verify_work_unit(client, D, scratch, headers, results[1]['task_id'])
        verify_refutation(client, results[1], dict(seat, headers=headers))
        verify_staged_publication(client, results)
        verify_lockbox_compiler(scratch)
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning'))
    listener = threading.Thread(target=server.run)
    listener.start()
    try:
        deadline = time.monotonic() + 20
        while listener.is_alive() and not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started
        address = f'http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}'
        subprocess.run(['node', str(ROOT / 'tests/gpt5/verify_fleet_cards.cjs'), str(scratch), address],
                       env=os.environ | {'TEMP': str(scratch), 'TMP': str(scratch)}, check=True, timeout=60)
    finally:
        server.should_exit = True
        listener.join(timeout=20)
        F.set_store(None)
    for card in results:
        print(card['card'], card['case_id'], card['token_count'], len(card['raw_points']), flush=True)


if __name__ == '__main__':
    main()

"""研究集群参与层（fleet）：检验器、事件存储、GPU 队列轮询、任务与裁决生命周期。

覆盖 deploy/fleet_checker.py、deploy/fleet_service.py，以及 distributed_service 的显存字段与可选心跳体。
不加载模型，不访问网络。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

DEPLOY = Path(__file__).resolve().parents[2] / 'deploy'
sys.path.insert(0, str(DEPLOY.parent))
if str(DEPLOY) not in sys.path:
    sys.path.insert(0, str(DEPLOY))

import fleet_checker as C  # noqa: E402
import fleet_service as F  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def heldout_record(method: str = 'detect', name: str = 'HS-TEST') -> dict:
    items = [{'item_id': f'i{k}', 'text': f'text {k}'} for k in range(10)]
    truth = {f'i{k}': (k < 5 if method == 'detect' else float(k)) for k in range(10)}
    return {'schema': 'heldout_set.v1', 'heldout_set': name, 'model': 'qwen3-4b',
            'unit': {'layer': 18, 'neuron': 1, 'pole': 'pos'}, 'method': method, 'items': items, 'truth': truth,
            'baselines': {'random_direction': 0.55, 'neighbor': 0.62},
            'pass_rule': {'min_score': 0.7, 'margin': 0.05, 'min_coverage': 0.9}}


def test_payload(scores: dict, name: str = 'HS-TEST', method: str = 'detect', schema: str = C.SCHEMA_INTERPRETATION) -> dict:
    return {'schema': schema, 'heldout_set': name, 'explanation': '该神经元在……时激活',
            'predictions': [{'item_id': k, 'score': v} for k, v in scores.items()]}


def private_box(method='detect', name='HS-TEST'):
    record = heldout_record(method, name)
    record.update(schema=C.SCHEMA_PRIVATE, readout_layer=18, discovery_families=['discovery-independent'],
                  feature_sources={'early_signal': {'kind': 'upstream', 'layer': 17}}, max_submissions=2, max_per_node=2)
    record['pass_rule']['min_coverage'] = 1
    for index, row in enumerate(record['items']):
        row.update(text=f'SEALED {name} {index}', family_id=f'{name}-{index}', features={'early_signal': 5 - index})
    return record


class CheckerMetricTest(unittest.TestCase):
    def test_auc_rank_based_with_ties(self) -> None:
        self.assertEqual(C.auc([(0.9, True), (0.8, True), (0.2, False), (0.1, False)]), 1.0)
        self.assertEqual(C.auc([(0.1, True), (0.2, True), (0.8, False), (0.9, False)]), 0.0)
        self.assertEqual(C.auc([(0.5, True), (0.5, False)]), 0.5)
        self.assertIsNone(C.auc([(0.5, True), (0.4, True)]))

    def test_spearman_and_degenerate(self) -> None:
        self.assertAlmostEqual(C.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(C.spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        self.assertIsNone(C.spearman([1, 1, 1, 1], [1, 2, 3, 4]))
        self.assertIsNone(C.spearman([1, 2], [1, 2]))

    def test_heldout_validation(self) -> None:
        self.assertEqual(C.validate_heldout(heldout_record()), [])
        bad = heldout_record()
        bad['baselines'] = {}
        self.assertTrue(any('baselines' in e for e in C.validate_heldout(bad)))
        bad = heldout_record()
        bad['truth'].pop('i0')
        self.assertTrue(any('一一对应' in e for e in C.validate_heldout(bad)))
        bad = heldout_record()
        bad['truth'] = {k: True for k in bad['truth']}
        self.assertTrue(any('正负例' in e for e in C.validate_heldout(bad)))


class CheckerInterpretationTest(unittest.TestCase):
    def test_passes_only_above_baseline_plus_margin(self) -> None:
        record = heldout_record()
        good = {f'i{k}': (0.9 if k < 5 else 0.1) for k in range(10)}
        out = C.score_interpretation(test_payload(good), record)
        self.assertTrue(out['passed'], out)
        self.assertEqual(out['score'], 1.0)
        self.assertEqual(out['threshold'], 0.7)          # max(min_score 0.70, 0.62 + 0.05)
        self.assertEqual(C.score_interpretation(test_payload(good, schema='x.v1'), record)['passed'], False)

    def test_inverted_prediction_fails(self) -> None:
        bad = {f'i{k}': (0.1 if k < 5 else 0.9) for k in range(10)}
        out = C.score_interpretation(test_payload(bad), heldout_record())
        self.assertFalse(out['passed'])
        self.assertEqual(out['score'], 0.0)

    def test_low_coverage_fails_even_with_perfect_scores(self) -> None:
        partial = {f'i{k}': (0.9 if k < 5 else 0.1) for k in range(8)}   # 只预测 8/10
        out = C.score_interpretation(test_payload(partial), heldout_record())
        self.assertFalse(out['passed'])
        self.assertEqual(out['coverage'], 0.8)
        self.assertTrue(any('覆盖率' in r for r in out['fail_reasons']))

    def test_unseen_items_and_unknown_items(self) -> None:
        record = heldout_record()
        out = C.score_interpretation(test_payload({'i0': 0.9, 'zzz': 0.1}), record)
        self.assertTrue(out['errors'])
        self.assertFalse(out['passed'])
        self.assertIsNone(C.score_interpretation(test_payload({'i0': 0.9}), {'heldout_set': 'OTHER'})['score'])

    def test_rank_method_uses_spearman(self) -> None:
        record = heldout_record('rank')
        out = C.score_interpretation(test_payload({f'i{k}': float(k) for k in range(10)}, method='rank'), record)
        self.assertEqual(out['metric'], 'spearman')
        self.assertTrue(out['passed'], out)
        out = C.score_interpretation(test_payload({f'i{k}': float(-k) for k in range(10)}, method='rank'), record)
        self.assertFalse(out['passed'])
        self.assertEqual(out['score'], -1.0)

    def test_rule_and_refutation(self) -> None:
        self.assertEqual(C.evaluate_rule({'path': 'metrics.auc', 'op': '>=', 'value': 0.7}, {'metrics': {'auc': 0.8}})['verdict'], 'passed')
        self.assertEqual(C.evaluate_rule({'path': 'metrics.auc', 'op': '>=', 'value': 0.7}, {'metrics': {'auc': 0.6}})['verdict'], 'failed')
        self.assertEqual(C.evaluate_rule({'path': 'metrics.auc', 'op': '>=', 'value': 0.7}, {'metrics': {}})['verdict'], 'inconclusive')
        self.assertEqual(C.evaluate_rule(None, {})['verdict'], 'inconclusive')
        self.assertTrue(C.validate_refutation({'schema': 'x', 'target_claim': 'CL-1', 'counterexample': 'c', 'evidence': 'e'}))
        self.assertEqual(C.validate_refutation({'schema': C.SCHEMA_REFUTATION, 'target_claim': 'CL-1',
                                                'counterexample': 'c', 'evidence': 'e'}), [])


class StoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = F.FleetStore(Path(self.temp.name) / 'fleet.sqlite3')

    def tearDown(self) -> None:
        self.store.close()
        self.temp.cleanup()

    def test_events_order_filter_and_since(self) -> None:
        a = self.store.emit('say', 'one', actor='SEAT-A', role='analyst')
        b = self.store.emit('verdict', 'two', role='auditor')
        self.assertGreater(b, a)
        self.assertEqual([e['text'] for e in self.store.events(0)], ['one', 'two'])
        self.assertEqual([e['text'] for e in self.store.events(a)], ['two'])
        self.assertEqual([e['text'] for e in self.store.events(0, kinds=['verdict'])], ['two'])
        self.assertEqual(self.store.last_event_id(), b)

    def test_seat_lifecycle_emits_join_and_leave_once(self) -> None:
        seat = self.store.seat_create('NODE-1', 'seat-a', 'redteam')
        self.assertTrue(self.store.seats()[0]['online'])
        later = time.time() + F.SEAT_ONLINE_WINDOW + 1
        self.assertEqual(self.store.expire_seats(later), 1)
        self.assertEqual(self.store.expire_seats(later + 1), 0)
        self.assertEqual([e['kind'] for e in self.store.events()], ['leave'])
        self.store.seat_touch(seat['seat_id'], 'working', 'FT-1')
        self.assertEqual([e['kind'] for e in self.store.events()], ['leave', 'join'])
        self.assertEqual(self.store.counts()['online_seats'], 1)

    def test_task_lifecycle_and_lease_expiry_reopens(self) -> None:
        task = self.store.task_create('analysis', 't', {}, {'hypothesis': 'h', 'prediction': 'p', 'pass_criteria': 'a', 'fail_criteria': 'b'}, 'admin')
        self.assertEqual(task['status'], 'open')
        self.assertEqual(task['contract_id'], C.content_id('FC-', task['contract']))
        first = self.store.task_claim(task['task_id'], 'SEAT-X', now=1000.0)
        self.assertEqual(first['seat_id'], 'SEAT-X')
        self.assertIsNone(self.store.task_claim(task['task_id'], 'SEAT-X', now=1000.0))   # 已被认领
        self.assertTrue(self.store.task_heartbeat(task['task_id'], 'SEAT-X', now=1010.0))   # 续租到 1010 + 租约
        self.assertFalse(self.store.task_heartbeat(task['task_id'], 'SEAT-OTHER', now=1010.0))
        self.assertEqual(self.store.expire_tasks(1010.0 + F.TASK_LEASE_SECONDS - 1), 0)
        self.assertEqual(self.store.expire_tasks(1010.0 + F.TASK_LEASE_SECONDS + 5), 1)
        self.assertEqual(self.store.task_get(task['task_id'])['status'], 'open')
        self.assertEqual(self.store.expire_tasks(1010.0 + F.TASK_LEASE_SECONDS + 6), 0)
        self.assertEqual([e['kind'] for e in self.store.events()], ['expire'])
        self.store.task_claim(task['task_id'], 'SEAT-Y', now=2000.0)
        done = self.store.task_complete(task['task_id'], 'SEAT-Y', 'done', {'x': 1}, now=2001.0)
        self.assertEqual(done['status'], 'done')
        self.assertEqual(done['result'], {'x': 1})
        self.assertEqual(self.store.counts()['tasks'], {'done': 1})

    def test_heldout_public_view_hides_truth(self) -> None:
        record = self.store.heldout_create(heldout_record(), 'admin')
        public = C.heldout_public(self.store.heldout_get('HS-TEST'))
        self.assertNotIn('truth', public)
        self.assertNotIn('truth', json.dumps(public))
        self.assertEqual(public['n_items'], 10)
        self.assertEqual(record['evidence_sha'][:3], 'HS-')
        self.assertEqual(self.store.heldout_list(), ['HS-TEST'])


QUEUE_DDL = '''
CREATE TABLE nodes(node_id TEXT PRIMARY KEY, name TEXT, gpu TEXT, model TEXT, dtype TEXT, last_seen REAL);
CREATE TABLE templates(tm_id TEXT PRIMARY KEY, name TEXT);
CREATE TABLE tasks(task_id TEXT PRIMARY KEY, tm_id TEXT, node_id TEXT, status TEXT, claimed_at REAL, lease_until REAL,
                   done_at REAL, result_sha TEXT, note TEXT, shard TEXT);
CREATE TABLE results(sha TEXT PRIMARY KEY, tm_id TEXT, model_id TEXT, kind TEXT, size INTEGER);
CREATE TABLE audits(result_sha TEXT PRIMARY KEY, status TEXT, note TEXT);
CREATE TABLE census_leases(lease_id TEXT PRIMARY KEY, job_id TEXT, shard TEXT, node_id TEXT, status TEXT, claimed_at REAL,
                           lease_until REAL, done_at REAL, note TEXT);
CREATE TABLE census_results(lease_id TEXT PRIMARY KEY, job_id TEXT, shard TEXT, status TEXT, reviewed_by TEXT);
'''


class PollerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dist = Path(self.temp.name) / 'dist.sqlite3'
        self.store = F.FleetStore(Path(self.temp.name) / 'fleet.sqlite3')
        conn = sqlite3.connect(str(self.dist))
        conn.executescript(QUEUE_DDL)
        conn.executemany('INSERT INTO nodes VALUES(?,?,?,?,?,?)', [
            ('NODE-1', 'gpu-box-1', 'RTX 5080', 'qwen3-4b', 'bf16', time.time()),
            ('NODE-2', 'gpu-box-2', 'RTX 4090', 'glm4', 'bf16', time.time())])
        conn.execute("INSERT INTO templates VALUES('TM-A', '模板 A')")
        conn.commit()
        conn.close()

    def tearDown(self) -> None:
        self.store.close()
        self.temp.cleanup()

    def sql(self, query: str, args: tuple = ()) -> None:
        conn = sqlite3.connect(str(self.dist))
        conn.execute(query, args)
        conn.commit()
        conn.close()

    def kinds(self) -> list:
        return [e['kind'] for e in self.store.events()]

    def test_baseline_then_each_transition_emitted_once(self) -> None:
        self.sql("INSERT INTO tasks(task_id,tm_id,node_id,status) VALUES('T-OLD','TM-A','NODE-1','done')")
        self.assertEqual(self.store.poll_once(self.dist), 0)                 # 首次只建基线
        self.assertEqual(self.kinds(), [])
        self.sql("INSERT INTO tasks(task_id,tm_id,node_id,status) VALUES('T-1','TM-A',NULL,'queued')")
        self.store.poll_once(self.dist)
        self.sql("UPDATE tasks SET status='claimed',node_id='NODE-1',shard='3/9' WHERE task_id='T-1'")
        self.store.poll_once(self.dist)
        self.sql("UPDATE tasks SET status='done',result_sha='abcdef0123456789' WHERE task_id='T-1'")   # 行离开活跃集合
        self.store.poll_once(self.dist)
        self.sql("INSERT INTO results VALUES('abcdef0123456789','TM-A','qwen3-4b','real',4096)")
        self.sql("INSERT INTO audits VALUES('abcdef0123456789','passed','ok')")
        self.store.poll_once(self.dist)
        self.assertEqual(self.store.poll_once(self.dist), 0)                 # 重复轮询不重复发
        self.assertEqual(self.kinds(), ['queued', 'claim', 'done', 'upload', 'verdict'])
        done = self.store.events(0, kinds=['done'])[0]
        self.assertEqual(done['meta']['sha'], 'abcdef0123456789')
        self.assertIn('gpu-box-1', done['text'])
        verdict = self.store.events(0, kinds=['verdict'])[0]
        self.assertEqual(verdict['meta']['scope'], 'fact_layer')

    def test_census_claims_results_and_dispute(self) -> None:
        self.store.poll_once(self.dist)
        self.sql("INSERT INTO census_leases(lease_id,job_id,shard,node_id,status) VALUES('L-1','CJ-1','2/10','NODE-2','claimed')")
        self.store.poll_once(self.dist)
        self.sql("UPDATE census_leases SET status='done' WHERE lease_id='L-1'")
        self.store.poll_once(self.dist)
        self.sql("INSERT INTO census_results VALUES('L-1','CJ-1','2/10','accepted',NULL)")
        self.store.poll_once(self.dist)
        self.sql("UPDATE census_results SET status='disputed' WHERE lease_id='L-1'")
        self.store.poll_once(self.dist)
        self.sql("UPDATE census_results SET status='accepted',reviewed_by='admin' WHERE lease_id='L-1'")
        self.store.poll_once(self.dist)
        self.assertEqual(self.store.poll_once(self.dist), 0)
        self.assertEqual(self.kinds(), ['claim', 'done', 'verdict', 'verdict', 'verdict'])
        texts = [e['text'] for e in self.store.events(0, kinds=['verdict'])]
        self.assertIn('不一致', texts[1])
        self.assertIn('通过', texts[2])

    def test_missing_database_is_not_an_error(self) -> None:
        self.assertEqual(self.store.poll_once(Path(self.temp.name) / 'nope.sqlite3'), 0)


class FakeAuth:
    def __init__(self) -> None:
        self.nodes = {'tok-planner': 'NODE-P', 'tok-analyst': 'NODE-N', 'tok-red': 'NODE-R', 'tok-obs': 'NODE-O'}
        self.admin_tokens = {'admin-token'}

    def node(self, token: str) -> dict:
        if token not in self.nodes:
            raise HTTPException(401, 'bad node token')
        return {'node_id': self.nodes[token]}

    def is_admin(self, admin_token: str, authorization: str) -> bool:
        return admin_token in self.admin_tokens or authorization == 'Bearer admin-session'


ADMIN = {'X-Admin-Token': 'admin-token'}


class PollerLifecycleTest(unittest.TestCase):
    """轮询线程能停、能重启；停止时关闭参与层连接（中心 shutdown 调用）。"""

    def test_stop_then_restart(self) -> None:
        keys = ('AI2050_FLEET_DB', 'AI2050_FLEET_DIST_DB')
        saved = {k: os.environ.get(k) for k in keys}
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        try:
            os.environ['AI2050_FLEET_DB'] = str(Path(temp.name) / 'fleet.sqlite3')
            os.environ['AI2050_FLEET_DIST_DB'] = str(Path(temp.name) / 'dist.sqlite3')
            F.set_store(None)
            F.start_poller()
            F.start_poller()                                   # 幂等
            self.assertEqual(len(F._poller), 1)
            F.stop_poller(timeout=10)
            self.assertEqual(F._poller, [])
            self.assertFalse([t for t in threading.enumerate() if t.name == 'fleet-poller'])
            self.assertIsNone(F._store)                        # 连接已关闭、存储已释放
            F.start_poller()                                   # 可以再次启动
            self.assertEqual(len(F._poller), 1)
            F.stop_poller(timeout=10)
            self.assertEqual(F._poller, [])
        finally:
            F.stop_poller(timeout=10)
            F.set_store(None)
            temp.cleanup()
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class ApiTest(unittest.TestCase):
    observer: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._env = {k: os.environ.get(k) for k in ('AI2050_DIST_DIR', 'AI2050_DIST_ADMIN_TOKEN', 'AI2050_FLEET_DB',
                                                   'AI2050_FLEET_DIST_DB', 'AI2050_FLEET_TRUSTED_NODES',
                                                   'AI2050_FLEET_EXTERNAL_PARTICIPATION')}
        os.environ['AI2050_DIST_DIR'] = str(Path(cls.temp.name) / 'center')
        os.environ.setdefault('AI2050_DIST_ADMIN_TOKEN', 'test-admin-token')
        os.environ['AI2050_FLEET_DB'] = str(Path(cls.temp.name) / 'fleet.sqlite3')
        os.environ['AI2050_FLEET_DIST_DB'] = str(Path(cls.temp.name) / 'dist.sqlite3')
        os.environ['AI2050_FLEET_TRUSTED_NODES'] = 'NODE-P,NODE-N,NODE-R,NODE-O'
        os.environ.pop('AI2050_FLEET_EXTERNAL_PARTICIPATION', None)
        F.set_store(None)
        F._last_say.clear()
        cls._auth, F._auth = F._auth, FakeAuth()
        app = FastAPI()
        app.include_router(F.router)
        app.include_router(F.page_router)
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        F._auth = cls._auth
        F.set_store(None)
        for k, v in cls._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        cls.temp.cleanup()

    def seat(self, token: str, label: str, role: str) -> dict:
        r = self.client.post('/api/fleet/seats', json={'label': label, 'role': role, 'model': 'test-model'}, headers={'X-Node-Token': token})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()

    def test_01_admin_only_heldout_and_truth_is_private(self) -> None:
        record = private_box()
        denied = self.client.post('/api/fleet/heldout', json=record)
        self.assertEqual(denied.status_code, 401)
        r = self.client.post('/api/fleet/heldout', json=record, headers=ADMIN)
        self.assertEqual(r.status_code, 201, r.text)
        self.assertEqual(self.client.get('/api/fleet/heldout/HS-TEST').status_code, 401)
        metadata = self.client.get('/api/fleet/heldout/HS-TEST', headers=ADMIN).json()
        self.assertEqual(set(metadata), {'schema', 'heldout_set', 'evidence_sha', 'method'})
        self.assertEqual(self.client.post('/api/fleet/heldout', json=dict(record, max_per_node=1), headers=ADMIN).status_code, 409)
        self.assertEqual(self.client.post('/api/fleet/heldout', json=dict(record, heldout_set='HS-ALIAS'), headers=ADMIN).status_code, 409)
        bad = dict(record, heldout_set='HS-BAD', baselines={})
        self.assertEqual(self.client.post('/api/fleet/heldout', json=bad, headers=ADMIN).status_code, 422)
        ranked = self.client.post('/api/fleet/heldout', json=private_box('rank', 'HS-RANK'), headers=ADMIN)
        self.assertEqual(ranked.status_code, 201, ranked.text)

    def test_02_task_creation_permissions_and_approval(self) -> None:
        contract = {'hypothesis': 'H', 'prediction': 'P', 'pass_criteria': 'A', 'fail_criteria': 'B', 'heldout_set': 'HS-TEST'}
        planner = self.seat('tok-planner', 'planner-1', 'planner')
        analyst = self.seat('tok-analyst', 'analyst-1', 'analyst')
        self.observer = self.seat('tok-obs', 'observer-1', 'observer')
        ApiTest.observer = self.observer                      # unittest 每个用例新建实例：走类属性
        incomplete = self.client.post('/api/fleet/tasks', json={'kind': 'analysis', 'title': 'x', 'contract': {}},
                                      headers={'X-Node-Token': 'tok-planner'})
        self.assertEqual(incomplete.status_code, 422)
        denied = self.client.post('/api/fleet/tasks', json={'kind': 'analysis', 'title': 'x', 'contract': contract},
                                  headers={'X-Node-Token': 'tok-analyst', **{}})
        self.assertEqual(denied.status_code, 403)
        missing = self.client.post('/api/fleet/tasks', json={'kind': 'analysis', 'title': 'x', 'contract': contract, 'seat_id': analyst['seat_id']},
                                   headers={'X-Node-Token': 'tok-analyst'})
        self.assertEqual(missing.status_code, 403)
        gpu = self.client.post('/api/fleet/tasks', json={'kind': 'gpu_request', 'title': '跑一个消融', 'contract': dict(contract, heldout_set=''), 'seat_id': planner['seat_id']},
                               headers={'X-Node-Token': 'tok-planner'})
        self.assertEqual(gpu.status_code, 201, gpu.text)
        self.assertEqual(gpu.json()['status'], 'proposed')                  # GPU 申请必须人工批准
        claim_denied = self.client.post(f"/api/fleet/tasks/{gpu.json()['task_id']}/claim", json={'seat_id': analyst['seat_id']},
                                        headers={'X-Node-Token': 'tok-analyst'})
        self.assertEqual(claim_denied.status_code, 409)
        approved = self.client.post(f"/api/fleet/tasks/{gpu.json()['task_id']}/approve", headers=ADMIN)
        self.assertEqual(approved.status_code, 422, approved.text)
        self.assertEqual(self.client.get(f"/api/fleet/tasks/{gpu.json()['task_id']}", headers=ADMIN).json()['status'], 'proposed')

    def test_03_interpretation_lifecycle_verdicts_and_refutation(self) -> None:
        contract = {'hypothesis': 'H', 'prediction': 'P', 'pass_criteria': 'A', 'fail_criteria': 'B', 'heldout_set': 'HS-TEST'}
        analyst = self.seat('tok-analyst', 'analyst-2', 'analyst')
        red = self.seat('tok-red', 'redteam-1', 'redteam')
        created = []
        for title in ('解释 A', '解释 B'):
            r = self.client.post('/api/fleet/tasks', json={'kind': 'interpretation', 'title': title, 'contract': contract,
                                                           'seat_id': analyst['seat_id']}, headers={'X-Node-Token': 'tok-analyst'})
            self.assertEqual(r.status_code, 403)                            # analyst 不能建任务
            r = self.client.post('/api/fleet/tasks', json={'kind': 'interpretation', 'title': title, 'contract': contract},
                                 headers=ADMIN)
            self.assertEqual(r.status_code, 201, r.text)
            created.append(r.json())
        listed = self.client.get('/api/fleet/open').json()
        self.assertEqual(listed['tasks'], [])
        self.assertNotIn('heldout', listed)

        tid = created[0]['task_id']
        denied = self.client.post(f'/api/fleet/tasks/{tid}/claim', json={'seat_id': self.observer['seat_id']},
                                  headers={'X-Node-Token': 'tok-obs'})
        self.assertEqual(denied.status_code, 403)
        self.assertEqual(self.client.post(f'/api/fleet/tasks/{tid}/claim', json={'seat_id': analyst['seat_id']},
                                          headers={'X-Node-Token': 'tok-analyst'}).status_code, 200)
        wrong = self.client.post(f'/api/fleet/tasks/{tid}/complete', json={'seat_id': red['seat_id'], 'status': 'done', 'result': {}},
                                 headers={'X-Node-Token': 'tok-red'})
        self.assertEqual(wrong.status_code, 409)
        good = {'schema': C.SCHEMA_EXECUTABLE, 'explanation': '上游信号预测激活',
                'program': {'kind': 'linear', 'weights': {'early_signal': 1}, 'bias': 0}}
        bad_shape = self.client.post(f'/api/fleet/tasks/{tid}/complete', json={'seat_id': analyst['seat_id'], 'status': 'done', 'result': {'test': {'schema': 'x'}}},
                                     headers={'X-Node-Token': 'tok-analyst'})
        self.assertEqual(bad_shape.status_code, 422)
        frozen = dict(good, heldout_set='HS-RANK')
        other = self.client.post(f'/api/fleet/tasks/{tid}/complete', json={'seat_id': analyst['seat_id'], 'status': 'done', 'result': {'test': frozen}},
                                 headers={'X-Node-Token': 'tok-analyst'})
        self.assertEqual(other.status_code, 422)                           # 不能换留出集
        done = self.client.post(f'/api/fleet/tasks/{tid}/complete', json={'seat_id': analyst['seat_id'], 'status': 'done', 'result': {'test': good}},
                                headers={'X-Node-Token': 'tok-analyst'})
        self.assertEqual(done.status_code, 200, done.text)
        self.assertEqual(done.json(), {'status': 'done', 'task_id': tid, 'receipt': 'received'})
        claim_id = self.client.get(f'/api/fleet/tasks/{tid}', headers=ADMIN).json()['result']['claim_id']
        self.assertEqual(self.client.get(f'/api/fleet/claims/{claim_id}', headers=ADMIN).json()['score']['passed'], True)

        tid2 = created[1]['task_id']
        self.client.post(f'/api/fleet/tasks/{tid2}/claim', json={'seat_id': analyst['seat_id']}, headers={'X-Node-Token': 'tok-analyst'})
        weak = dict(good, program=dict(good['program'], weights={'early_signal': -1}))
        failed = self.client.post(f'/api/fleet/tasks/{tid2}/complete', json={'seat_id': analyst['seat_id'], 'status': 'done', 'result': {'test': weak}},
                                  headers={'X-Node-Token': 'tok-analyst'})
        self.assertEqual(failed.status_code, 200)
        failed_id = self.client.get(f'/api/fleet/tasks/{tid2}', headers=ADMIN).json()['result']['claim_id']
        self.assertEqual(self.client.get(f'/api/fleet/claims/{failed_id}', headers=ADMIN).json()['score']['passed'], False)
        third = self.client.post('/api/fleet/tasks', headers=ADMIN, json={'kind': 'interpretation', 'title': '同锁箱第三次',
                                                                        'contract': contract}).json()['task_id']
        self.client.post(f'/api/fleet/tasks/{third}/claim', json={'seat_id': analyst['seat_id']}, headers={'X-Node-Token': 'tok-analyst'})
        over = self.client.post(f'/api/fleet/tasks/{third}/complete', headers={'X-Node-Token': 'tok-analyst'},
                                json={'seat_id': analyst['seat_id'], 'status': 'done', 'result': {'test': good}})
        self.assertEqual(over.status_code, 429)

        # 红队：反例指向通过的解释 → 标记争议 → 管理员裁决
        rt = self.client.post('/api/fleet/tasks', headers=ADMIN, json={
            'kind': 'redteam', 'title': '找 A 的反例', 'contract': {'hypothesis': 'H', 'prediction': 'P', 'pass_criteria': 'A',
                                                              'fail_criteria': 'B', 'target_claim': claim_id}})
        self.assertEqual(rt.status_code, 201, rt.text)
        rid = rt.json()['task_id']
        self.client.post(f'/api/fleet/tasks/{rid}/claim', json={'seat_id': red['seat_id']}, headers={'X-Node-Token': 'tok-red'})
        self.client.put(f'/api/fleet/tasks/{rid}/heartbeat', json={'seat_id': red['seat_id']}, headers={'X-Node-Token': 'tok-red'})
        missing_target = self.client.post(f'/api/fleet/tasks/{rid}/complete', headers={'X-Node-Token': 'tok-red'}, json={
            'seat_id': red['seat_id'], 'status': 'done', 'result': {'refutation': {
                'schema': C.SCHEMA_REFUTATION, 'target_claim': 'CL-NOPE', 'counterexample': 'c', 'evidence': 'e'}}})
        self.assertEqual(missing_target.status_code, 422)
        ref = self.client.post(f'/api/fleet/tasks/{rid}/complete', headers={'X-Node-Token': 'tok-red'}, json={
            'seat_id': red['seat_id'], 'status': 'done', 'result': {'refutation': {
                'schema': C.SCHEMA_REFUTATION, 'target_claim': claim_id, 'counterexample': 'c', 'evidence': 'e'}}})
        self.assertEqual(ref.status_code, 200, ref.text)
        checked = self.client.get(f'/api/fleet/tasks/{rid}', headers=ADMIN).json()
        self.assertEqual(checked['result']['verdict']['verdict'], 'comment')
        self.assertFalse(self.client.get(f'/api/fleet/claims/{claim_id}', headers=ADMIN).json()['disputed_by'])
        denied = self.client.post(f'/api/fleet/claims/{claim_id}/adjudicate', json={'decision': 'rejected', 'note': 'x'})
        self.assertEqual(denied.status_code, 401)
        adj = self.client.post(f'/api/fleet/claims/{claim_id}/adjudicate', headers={'Authorization': 'Bearer admin-session'},
                               json={'decision': 'bounded_rejected', 'note': '只在该分区成立'})
        self.assertEqual(adj.status_code, 200, adj.text)
        self.assertEqual(adj.json()['status'], 'bounded_rejected')

    def test_04_analysis_rule_and_failure_path(self) -> None:
        analyst = self.seat('tok-analyst', 'analyst-3', 'analyst')
        made = self.client.post('/api/fleet/tasks', headers=ADMIN, json={
            'kind': 'analysis', 'title': '规则任务', 'contract': {'hypothesis': 'H', 'prediction': 'P', 'pass_criteria': 'A', 'fail_criteria': 'B',
                                                           'rule': {'path': 'metrics.auc', 'op': '>=', 'value': 0.7}}})
        tid = made.json()['task_id']
        self.client.post(f'/api/fleet/tasks/{tid}/claim', json={'seat_id': analyst['seat_id']}, headers={'X-Node-Token': 'tok-analyst'})
        done = self.client.post(f'/api/fleet/tasks/{tid}/complete', json={'seat_id': analyst['seat_id'], 'status': 'done', 'result': {'metrics': {'auc': 0.75}}},
                                headers={'X-Node-Token': 'tok-analyst'})
        self.assertEqual(done.status_code, 200)
        result = self.client.get(f'/api/fleet/tasks/{tid}', headers=ADMIN).json()['result']
        self.assertEqual(result['verdict']['verdict'], 'passed')
        self.assertTrue(result['verdict']['pending_review'])
        other = self.client.post('/api/fleet/tasks', headers=ADMIN, json={
            'kind': 'analysis', 'title': '失败任务', 'contract': {'hypothesis': 'H', 'prediction': 'P', 'pass_criteria': 'A', 'fail_criteria': 'B'}})
        self.client.post(f"/api/fleet/tasks/{other.json()['task_id']}/claim", json={'seat_id': analyst['seat_id']}, headers={'X-Node-Token': 'tok-analyst'})
        failed = self.client.post(f"/api/fleet/tasks/{other.json()['task_id']}/complete", json={'seat_id': analyst['seat_id'], 'status': 'failed', 'note': '跑不了'},
                                  headers={'X-Node-Token': 'tok-analyst'})
        self.assertEqual(failed.json()['status'], 'failed')

    def test_05_state_claims_say_ratelimit_and_pages(self) -> None:
        state = self.client.get('/api/fleet/state').json()
        self.assertEqual(state['counts']['claims'].get('tested_passed', 0), 0)   # 唯一通过的解释已被裁为 bounded_rejected
        self.assertEqual(state['counts']['claims'], {})
        self.assertEqual(state['schema'], 'fleet_state.v1')
        self.assertIn('registry', state)
        events = self.client.get('/api/fleet/events?kinds=say,verdict&limit=500').json()['events']
        self.assertTrue(all(e['kind'] in ('say', 'verdict') for e in events))
        seat = self.seat('tok-red', 'talkative', 'redteam')
        first = self.client.post('/api/fleet/events', json={'seat_id': seat['seat_id'], 'text': '第一条'}, headers={'X-Node-Token': 'tok-red'})
        self.assertEqual(first.status_code, 201)
        self.assertEqual(self.client.post('/api/fleet/events', json={'seat_id': seat['seat_id'], 'text': '第二条'}, headers={'X-Node-Token': 'tok-red'}).status_code, 429)
        self.client.post('/api/fleet/events', json={'seat_id': seat['seat_id'], 'text': 'x'}, headers={'X-Node-Token': 'tok-analyst'})
        live = self.client.get('/live')
        self.assertEqual(live.status_code, 200)
        self.assertIn('研究直播', live.text)
        self._check_sse_replays_events_after_since_id()
        join = self.client.get('/join.md?role=redteam')
        self.assertEqual(join.status_code, 200)
        self.assertIn('redteam', join.text)
        self.assertIn('/api/fleet/tasks/', join.text)
        self.assertIn('规则', join.text)
        self.assertEqual(self.client.get('/api/fleet/join.md').status_code, 200)
        self.assertEqual(self.client.get('/join.md?role=nobody').status_code, 422)

    def _check_sse_replays_events_after_since_id(self) -> None:
        """SSE 生成器是无限流，TestClient 会等完整响应；直接驱动生成器：第一轮补发 since_id 之后的事件，客户端断开后结束。"""
        from starlette.requests import Request
        since = F.store().last_event_id() - 3
        calls = []

        async def receive():
            calls.append(1)
            return {'type': 'http.request'} if len(calls) == 1 else {'type': 'http.disconnect'}

        request = Request({'type': 'http', 'method': 'GET', 'path': '/', 'query_string': b'', 'headers': []}, receive)

        async def run():
            resp = await F.stream(request, since_id=since)
            return resp, [chunk async for chunk in resp.body_iterator]

        resp, chunks = asyncio.run(run())
        self.assertEqual(resp.media_type, 'text/event-stream')
        self.assertEqual(chunks, [])  # 未发布事件及自由文本不进入 SSE

    def test_06_live_state_shape(self) -> None:
        live = self.client.get('/api/fleet/live/state').json()
        self.assertEqual(live['schema'], 'fleet_live.v1')
        self.assertEqual(live['frontier'], [])                             # 通过的解释被裁为 bounded_rejected 后离开前沿
        self.assertEqual(live['graveyard'], [])
        self.assertEqual(live['disputed'], [])
        self.assertEqual(live['nodes'], [])                                 # 没有队列库时不报错

    def test_07_public_card_allowlist_covers_detail_events_and_live(self) -> None:
        secret = 'PRIVATE-0D113'
        task = self.client.post('/api/fleet/tasks', headers=ADMIN, json={
            'kind': 'analysis', 'title': secret, 'spec': {'credentials': secret},
            'contract': {'hypothesis': secret, 'prediction': secret, 'pass_criteria': secret, 'fail_criteria': secret},
        }).json()
        url = f'/api/fleet/tasks/{task["task_id"]}'
        self.assertEqual(self.client.get(url).status_code, 404)
        card = {'domain': 'goodfire', 'title': '审核后的题名', 'goal': '复算原值', 'method': '冻结原题', 'novelty': '回执连接'}
        self.assertEqual(self.client.put(url + '/publication', json=card).status_code, 401)
        self.assertEqual(self.client.put(url + '/publication', json=dict(card, contract=secret), headers=ADMIN).status_code, 422)
        self.assertEqual(self.client.put(url + '/publication', json=card, headers=ADMIN).status_code, 200)
        for path in (url, '/api/fleet/tasks', '/api/fleet/open', '/api/fleet/events', '/api/fleet/live/state'):
            response = self.client.get(path)
            self.assertNotIn(secret, response.text, path)
            self.assertNotIn('spec', response.text, path)
            self.assertNotIn('heldout_set', response.text, path)
            self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertEqual(self.client.get(url).json()['title'], card['title'])
        self.assertEqual(self.client.get(url, headers=ADMIN).json()['spec']['credentials'], secret)
        headers = {'X-Node-Token': 'tok-obs'}
        with patch.dict(os.environ, {'AI2050_FLEET_TRUSTED_NODES': 'NODE-P', 'AI2050_FLEET_EXTERNAL_PARTICIPATION': '0'}):
            payload = {'label': '外部贡献者', 'role': 'analyst'}
            self.assertEqual(self.client.post('/api/fleet/seats', headers=headers, json=payload).status_code, 403)
            with patch.dict(os.environ, {'AI2050_FLEET_EXTERNAL_PARTICIPATION': '1'}):
                self.assertEqual(self.client.post('/api/fleet/seats', headers=headers, json=dict(payload, role='planner')).status_code, 403)
                seat = self.client.post('/api/fleet/seats', headers=headers, json=payload).json()['seat_id']
                claimed = self.client.post(url + '/claim', headers=headers, json={'seat_id': seat})
                self.assertEqual(claimed.status_code, 200, claimed.text)
                self.assertNotIn(secret, claimed.text)


class QueueSchemaTest(unittest.TestCase):
    """distributed_service 的加法改动：显存列、可选心跳体。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._env = {k: os.environ.get(k) for k in ('AI2050_DIST_DIR', 'AI2050_DIST_ADMIN_TOKEN')}
        os.environ['AI2050_DIST_DIR'] = str(Path(cls.temp.name) / 'center')
        os.environ.setdefault('AI2050_DIST_ADMIN_TOKEN', 'test-admin-token')
        import distributed_service as D
        cls.D = D
        _use_dist_dir(Path(cls.temp.name) / 'center')                   # 模块级路径：显式指向本类的临时目录
        app = FastAPI()
        app.include_router(D.router)
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        for k, v in cls._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        cls.temp.cleanup()

    def test_node_vram_columns_and_optional_heartbeat_body(self) -> None:
        c = self.client
        reg = c.post('/api/nodes/register', json={'name': 'gpu-box', 'gpu': 'RTX', 'vram_mb': 16384})
        self.assertEqual(reg.status_code, 201, reg.text)
        token = reg.json()['node_token']
        node = c.get('/api/nodes/me', headers={'X-Node-Token': token}).json()['node']
        self.assertEqual(node['vram_total_mb'], 16384)
        claim = c.post('/api/tasks/claim', headers={'X-Node-Token': token}, json={'model_id': 'x', 'vram_free_mb': 100})
        self.assertIn(claim.status_code, (200, 204))
        fresh = c.get('/api/nodes/me', headers={'X-Node-Token': token}).json()['node']
        self.assertEqual(fresh['vram_free_mb'], 100 if claim.status_code == 200 else None)   # 只在成功领取时落库
        tid = (claim.json() or {}).get('task_id', 'T-NONE') if claim.status_code == 200 else 'T-NONE'
        for body in (None, {}, {'vram_free_mb': 4096}):
            hb = c.put(f'/api/tasks/{tid}/heartbeat', headers={'X-Node-Token': token}, json=body)
            self.assertIn(hb.status_code, (200, 404), hb.text)             # 到达处理函数，不是 422
        node = c.get('/api/nodes/me', headers={'X-Node-Token': token}).json()['node']
        self.assertEqual(node['vram_free_mb'], 4096)
        bad = c.post('/api/nodes/register', json={'name': 'x', 'vram_mb': 'many'})
        self.assertEqual(bad.status_code, 422)

    def test_queued_unit_with_min_vram_skips_small_nodes(self) -> None:
        """冻结了 min_vram_mb 的 Work Unit：自报显存不足的节点跳过它；显存够或未自报的节点照常领取。"""
        D, c = self.D, self.client
        db = D._db()
        tpl = db.execute("SELECT * FROM templates WHERE status='open' AND COALESCE(research_adapter_json,'{}')='{}' "
                         "ORDER BY rowid").fetchone()
        self.assertIsNotNone(tpl, '中心没有开放模板')
        ref = {'model_id': '', 'precision': '', 'model_snapshot_id': '', 'tokenizer_sha256': '', 'seed': 0,
               'template_design_sha': tpl['design_sha'], 'template_version': int(tpl['version']),
               'resource_request': {'min_vram_mb': 24000}}
        with D._db_lock:
            db.execute("INSERT OR REPLACE INTO tasks(task_id,tm_id,status,research_ref_json) VALUES(?,?,?,?)",
                       ('T-VRAM', tpl['tm_id'], 'queued', json.dumps(ref)))
            db.commit()

        def node(vram: dict) -> str:
            reg = c.post('/api/nodes/register', json={'name': 'n', **vram})
            self.assertEqual(reg.status_code, 201, reg.text)
            return reg.json()['node_token']

        small = node({'gpu': 'RTX 4090', 'vram_mb': 24576})
        claim = c.post('/api/tasks/claim', headers={'X-Node-Token': small}, json={'tm_id': tpl['tm_id'], 'vram_free_mb': 8000})
        self.assertEqual(claim.status_code, 200, claim.text)
        self.assertNotEqual(claim.json()['task_id'], 'T-VRAM')              # 显存不够：不派这一单
        big = node({'gpu': 'RTX 5090', 'vram_mb': 32768})
        claim = c.post('/api/tasks/claim', headers={'X-Node-Token': big}, json={'tm_id': tpl['tm_id'], 'vram_free_mb': 30000})
        self.assertEqual(claim.status_code, 200, claim.text)
        self.assertEqual(claim.json()['task_id'], 'T-VRAM')


def _use_dist_dir(path: Path) -> None:
    """让已导入的 distributed_service 指向一个新的空数据目录（它把路径存在模块级）。"""
    import distributed_service as D
    D._DATA_DIR = Path(path)
    D._conn = None
    D._tls = threading.local()


class GpuLockTest(unittest.TestCase):
    """node_agent.GpuModelLock：同一台机器一次只让一个 runner 占 GPU；按 mtime 判活，不用 os.kill。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._env = os.environ.get('AI2050_GPU_LOCK_DIR'), os.environ.get('AI2050_GPU_LOCK')
        os.environ['AI2050_GPU_LOCK_DIR'] = str(Path(self.temp.name) / 'locks')
        os.environ.pop('AI2050_GPU_LOCK', None)
        import node_agent as A
        self.A = A

    def tearDown(self) -> None:
        d, flag = self._env
        os.environ.pop('AI2050_GPU_LOCK_DIR', None)
        os.environ.pop('AI2050_GPU_LOCK', None)
        if d:
            os.environ['AI2050_GPU_LOCK_DIR'] = d
        if flag:
            os.environ['AI2050_GPU_LOCK'] = flag
        self.temp.cleanup()

    def test_second_runner_waits_then_times_out_and_release_frees(self) -> None:
        A = self.A
        first = A.GpuModelLock('model-A', 'T-1', wait=5)
        first.acquire()
        try:
            holder = json.loads(first.path.read_text(encoding='utf-8'))
            self.assertEqual((holder['model'], holder['task'], holder['pid']), ('model-A', 'T-1', os.getpid()))
            second = A.GpuModelLock('model-B', 'T-2', wait=0.01)
            with self.assertRaisesRegex(RuntimeError, 'GPU 模型锁忙'):
                second.acquire()                                        # 冷却只在两个真实模型目录之间生效，这里立即超时
            self.assertFalse(second._held)
        finally:
            first.release()
        self.assertFalse(first.path.exists())
        self.assertEqual(json.loads(first.last.read_text(encoding='utf-8'))['model'], 'model-A')
        again = A.GpuModelLock('model-B', 'T-3', wait=5)
        again.acquire()
        again.release()

    def test_stale_lock_is_taken_over(self) -> None:
        A = self.A
        stale = A.GpuModelLock('model-A', 'T-dead', wait=5)
        stale.path.parent.mkdir(parents=True, exist_ok=True)
        stale._write()
        old = time.time() - A.GPU_LOCK_STALE - 60
        os.utime(stale.path, (old, old))
        fresh = A.GpuModelLock('model-B', 'T-new', wait=5)
        fresh.acquire()                                                 # 持有者 3 分钟没刷新：视为已死
        try:
            self.assertEqual(json.loads(fresh.path.read_text(encoding='utf-8'))['task'], 'T-new')
        finally:
            fresh.release()

    def test_cooldown_between_real_models_and_disable_switch(self) -> None:
        A = self.A
        real_model = str(Path(self.temp.name))                         # 真实目录才算「真模型」
        quick = A.GpuModelLock(real_model, 'T-2', wait=5, cooldown=0.2)
        quick.path.parent.mkdir(parents=True, exist_ok=True)
        quick.last.write_text(json.dumps({'model': '/other/model', 'ts': time.time()}), encoding='utf-8')
        t0 = time.monotonic()
        quick.acquire()
        self.assertGreaterEqual(time.monotonic() - t0, 0.15)            # 换模型要等显存释放
        quick.release()
        os.environ['AI2050_GPU_LOCK'] = 'off'
        off = A.GpuModelLock('model-Z', 'T-3', wait=5)
        off.acquire()
        off.release()
        self.assertFalse(off.path.exists())


class PlannerIntegrationTest(unittest.TestCase):
    """规划席位 ↔ 中心 全链路（进程内 uvicorn，真鉴权，文件交接）：注册→席位→写请求→回写→提交带合同的任务。"""

    @classmethod
    def setUpClass(cls) -> None:
        import uvicorn
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.temp.name)
        cls.root = root
        cls._env = {k: os.environ.get(k) for k in ('AI2050_DIST_DIR', 'AI2050_DIST_ADMIN_TOKEN', 'AI2050_FLEET_DB',
                                                   'AI2050_FLEET_DIST_DB', 'AI2050_FLEET_TRUSTED_NODES')}
        os.environ.setdefault('AI2050_DIST_ADMIN_TOKEN', 'test-admin-token')
        os.environ['AI2050_FLEET_DB'] = str(root / 'fleet.sqlite3')
        os.environ['AI2050_FLEET_DIST_DB'] = str(root / 'center' / 'dist.sqlite3')
        F.set_store(None)
        import distributed_service as D
        _use_dist_dir(root / 'center')
        app = FastAPI()
        app.include_router(D.router)
        app.include_router(F.router)
        app.include_router(F.page_router)
        cls.server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning', lifespan='off'))
        threading.Thread(target=cls.server.run, daemon=True).start()
        deadline = time.time() + 30
        while not cls.server.started and time.time() < deadline:
            time.sleep(0.05)
        assert cls.server.started, '进程内中心未启动'
        cls.port = cls.server.servers[0].sockets[0].getsockname()[1]
        cls.handoff = root / 'handoff'
        (root / 'registry-empty').mkdir()
        from node_agent import http_json
        origin = f'http://127.0.0.1:{cls.port}'
        _, creds = http_json(origin + '/api/nodes/register', 'POST', {'name': 'trusted-planner-fixture'})
        os.environ['AI2050_FLEET_TRUSTED_NODES'] = creds['node_id']
        data = root / 'planner'
        data.mkdir()
        (data / 'node_credentials.json').write_text(json.dumps(dict(creds, server=origin)), encoding='utf-8')
        cls.token = creds['node_token']

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.should_exit = True
        for k, v in cls._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        F.set_store(None)
        cls.temp.cleanup()

    def run_planner(self) -> None:
        import fleet_planner as P
        backup = sys.argv
        sys.argv = ['fleet_planner.py', '--server', f'http://127.0.0.1:{self.port}', '--data-dir', str(self.root / 'planner'),
                    '--label', 'planner-t', '--handoff-dir', str(self.handoff), '--handoff-wait', '0',
                    '--registry', str(self.root / 'registry-empty'), '--once']
        try:
            P.main()
        finally:
            sys.argv = backup

    def api(self, path: str) -> dict:
        import urllib.request
        request = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', headers={'X-Node-Token': self.token})
        with urllib.request.urlopen(request, timeout=10) as r:
            return json.loads(r.read().decode('utf-8'))

    def test_register_plan_submit_and_stale_response_is_ignored(self) -> None:
        self.run_planner()                                                # 周期 1：没有回写 → 只写请求
        req = json.loads((self.handoff / 'plan_request.json').read_text(encoding='utf-8'))
        self.assertEqual(req['schema'], 'fleet_plan_request.v1')
        self.assertEqual(req['registry'], {})                             # 不存在的 registry 目录：返回空，不猜
        self.assertEqual(req['open_titles'], [])
        self.assertEqual(len(req['rules']), 5)
        self.assertEqual(req['max_tasks'], 5)
        self.assertTrue((self.root / 'planner' / 'node_credentials.json').is_file())
        seat = json.loads((self.root / 'planner' / 'fleet_seat.json').read_text(encoding='utf-8'))
        self.assertEqual(seat['role'], 'planner')
        self.assertEqual(self.api('/api/fleet/tasks')['tasks'], [])
        self.assertEqual(self.api('/api/fleet/events')['events'], [])

        contract = {'hypothesis': 'H', 'prediction': 'P', 'pass_criteria': 'A', 'fail_criteria': 'B'}
        plan = {'say': '先证伪最脆弱的一环', 'tasks': [
            {'kind': 'analysis', 'title': '分析一', 'spec': {}, 'contract': dict(contract, rule={'path': 'metrics.auc', 'op': '>=', 'value': 0.7})},
            {'kind': 'gpu_request', 'title': '跑消融', 'spec': {'template': 'TM-01'}, 'contract': contract},
            {'kind': 'interpretation', 'title': '没留出集', 'spec': {}, 'contract': contract},      # 丢弃：缺 heldout_set
            {'kind': 'redteam', 'title': '没目标', 'spec': {}, 'contract': contract},               # 丢弃：缺 target_claim
            {'kind': 'mystery', 'title': '类型不存在', 'spec': {}, 'contract': contract},          # 丢弃
            {'kind': 'analysis', 'title': '合同不全', 'spec': {}, 'contract': {'hypothesis': 'H'}},  # 丢弃
        ]}
        (self.handoff / 'plan_response.json').write_text(json.dumps(plan, ensure_ascii=False), encoding='utf-8')
        time.sleep(0.05)
        self.run_planner()                                                # 周期 2：消费回写 → 提交 2 个任务
        tasks = {t['title']: t for t in self.api('/api/fleet/tasks')['tasks']}
        self.assertEqual(set(tasks), {'分析一', '跑消融'})
        self.assertEqual(tasks['分析一']['status'], 'open')
        self.assertEqual(tasks['分析一']['created_by'], seat['seat_id'])
        self.assertEqual(tasks['跑消融']['status'], 'proposed')           # GPU 申请必须等管理员批准
        self.assertEqual(tasks['跑消融']['contract_id'][:3], 'FC-')
        events = self.api('/api/fleet/events?limit=500')['events']
        self.assertEqual(events, [])
        self.assertEqual([e['kind'] for e in F.store().events()], ['join', 'say', 'propose', 'propose'])

        self.run_planner()                                                # 周期 3：同一份旧回写不再消费，也不重复发言
        events = self.api('/api/fleet/events?limit=500')['events']
        self.assertEqual(events, [])
        self.assertEqual(len(self.api('/api/fleet/tasks')['tasks']), 2)
        state = json.loads((self.root / 'planner' / 'plan_state.json').read_text(encoding='utf-8'))
        resp_mtime = (self.handoff / 'plan_response.json').stat().st_mtime
        self.assertAlmostEqual(state['consumed_mtime'], resp_mtime, places=3)
        seats = self.api('/api/fleet/seats')['seats']
        self.assertEqual(seats, [])
        self.assertEqual(self.api('/api/fleet/state')['counts']['tasks'].get('proposed', 0), 0)

    def test_validate_and_closeout_draft_never_touches_memo(self) -> None:
        import fleet_planner as P
        good = {'hypothesis': 'H', 'prediction': 'P', 'pass_criteria': 'A', 'fail_criteria': 'B'}
        plan = {'tasks': [
            {'kind': 'analysis', 'title': 'a', 'contract': good},
            {'kind': 'interpretation', 'title': 'i', 'contract': dict(good, heldout_set='HS-1')},
            {'kind': 'redteam', 'title': 'r', 'contract': dict(good, target_claim='CL-1')},
            {'kind': 'redteam', 'title': 'bad', 'contract': good},
            'garbage', {'kind': 'analysis', 'title': 3, 'contract': good},
            {'kind': 'analysis', 'title': 'x' * 300, 'contract': good}]}
        out = P.Planner.validate(plan, 10)
        self.assertEqual([t['title'][:8] for t in out], ['a', 'i', 'r', 'x' * 8])
        self.assertEqual(len(out[3]['title']), 200)
        self.assertEqual([t['title'] for t in P.Planner.validate(plan, 2)], ['a', 'i'])

        args = argparse.Namespace(server=f'http://127.0.0.1:{self.port}', data_dir=str(self.root / 'p2'), label='p2',
                                  provider='x', model='', prompt_version='v', handoff_dir=str(self.root / 'p2' / 'handoff'),
                                  handoff_wait=0, registry='', llm_url='', llm_model='', llm_key_env='X', llm_timeout=1,
                                  max_tasks=5, interval=600, once=True, dry_run=True)
        Path(args.data_dir).mkdir(parents=True, exist_ok=True)
        p = P.Planner(args)
        request = {'registry': {'project': {'current_bottleneck': 'B'}},
                   'done_tasks': [{'task_id': 'FT-1', 'kind': 'interpretation', 'title': 't', 'status': 'done',
                                   'verdict': {'verdict': 'tested_passed'}, 'claim_id': 'CL-1'}]}
        draft = p.write_closeout({'closeout_draft': '草稿文字'}, request)
        self.assertIsNotNone(draft)
        text = draft.read_text(encoding='utf-8')
        self.assertIn('closeout 草稿', text)
        self.assertIn('| FT-1 | interpretation | t | tested_passed | CL-1 |', text)
        self.assertIn('不是研究记录', text)
        self.assertIsNone(p.write_closeout({'closeout_draft': 'again'}, request))    # 一小时内不重复写
        self.assertIsNone(p.write_closeout(None, {'done_tasks': []}))               # 没内容不写
        self.assertFalse(list(self.root.rglob('AGI_*MEMO*')))


if __name__ == '__main__':
    unittest.main()

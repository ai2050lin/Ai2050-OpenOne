"""Isolated engineering fixtures for tools/archive_backlog.py; never submit these as real research evidence.

本文件里的服务器是进程内的真实归档服务与真实清单协议，不联网、不读真实运行目录。
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from shared.dist_protocol.test_archive import Archive
from deploy import test_archive_service as api
from deploy.test_archive_client import Client, save as save_archive
from deploy.storage_policy import check_write

TEMP = check_write(ROOT / 'tests/glm5_temp/test_archive_backlog_20261130', 100 * 2**20)
TEMP.mkdir(parents=True, exist_ok=True)
SPEC = importlib.util.spec_from_file_location('archive_backlog_tool', ROOT / 'tools/archive_backlog.py')
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

ROLE = {'test.py': 'script', 'questions.jsonl': 'questions', 'protocol.json': 'protocol',
        'reproducibility.json': 'reproducibility', 'output.log': 'log', 'conclusion.json': 'results',
        'case_results.jsonl': 'case_results', 'big.bin': 'native_field'}
FULL = {n: ('fixture:' + n).encode() for n in ROLE if n != 'big.bin'}
FAILED = {n: FULL[n] for n in ('test.py', 'questions.jsonl', 'protocol.json', 'reproducibility.json', 'output.log')}


def plan():
    return {'schema': 'research_test_plan.v1', 'kind': 'real', 'title': 'isolated engineering fixture',
            'objective': 'test the archive contract, no model', 'principle': 'controlled fixture',
            'hypothesis': 'identity and receipt remain consistent', 'alternatives': 'duplicate and missing objects',
            'criteria': 'all required fixture files read back', 'domains': ['KN', 'RS'], 'family_ids': ['KN-source'],
            'dataset': {'id': 'fixture', 'revision': 'v1', 'content_sha256': 'b'*64, 'split_manifest_sha256': 'c'*64,
                        'case_count': 1, 'exposure': 'engineering only'},
            'acquisition': {'model_id': 'fixture-no-model', 'model_snapshot': 'a'*64, 'tokenizer_sha256': 'd'*64,
                            'inputs_sha256': 'e'*64, 'code_sha256': 'f'*64, 'environment_sha256': '1'*64,
                            'precision': 'fixture', 'seed': 19, 'generation': {},
                            'capture': {'layers': 'all', 'readouts': ['final'], 'boundary': 'residual'}},
            'analysis': {'method_version': 'fixture-v1', 'code_sha256': '2'*64, 'scoring_sha256': '3'*64,
                         'selection': {'split': 'discovery'}, 'required_artifact_roles': ['native_field']}}


class ArchiveBacklogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TEMP)
        self.base = Path(self.tmp.name)
        self.proj = self.base / 'proj'
        self.store = Archive(self.base / 'archive')
        self.actor = 'center-admin'

        def auth(token):
            if token != 'engineering-token':
                raise HTTPException(401, 'not authorized')
        service = SimpleNamespace(_DATA_DIR=self.base, _auth_admin=auth,
                                  _auth_call=lambda *_: (_ for _ in ()).throw(HTTPException(401)),
                                  _accounts=SimpleNamespace(require_admin=None))
        self.patches = [patch.object(api, 'services', return_value=service),
                        patch.object(api, 'archive', return_value=self.store),
                        patch.object(tool, 'ROOT', self.proj)]
        for p in self.patches:
            p.start()
        app = FastAPI()
        app.include_router(api.router)
        self.web = TestClient(app)
        self.headers = {'X-Admin-Token': 'engineering-token'}
        self.uploads = 0
        self.space_out = False
        test = self

        class Bridge(Client):
            def __init__(self, *_args, **_kwargs):
                self.request = test.request
        self.patches.append(patch.object(tool, 'Client', Bridge))
        self.patches[-1].start()

    def tearDown(self):
        self.web.close()
        for p in reversed(self.patches):
            p.stop()
        try:
            self.tmp.cleanup()
        except (SystemExit, OSError):
            # 本机的安全删除钩子对一次会话内的批量删除有上限，超限会中止清理；夹具目录留在
            # tests/glm5_temp/test_archive_backlog_20261130，可随时人工删除。
            pass

    def request(self, path, doc=None, method=None, raw=None):
        if self.space_out and path == '/uploads' and (method is None or method == 'POST'):
            raise RuntimeError('archive HTTP 507 at /uploads; local data retained') from None
        if path == '/uploads' and method is None:
            self.uploads += 1
        method = method or ('POST' if doc is not None else 'GET')
        kwargs = {'headers': self.headers}
        kwargs.update({'content': raw} if raw is not None else {'json': doc} if doc is not None else {})
        response = self.web.request(method, '/api/test-archive' + path, **kwargs)
        if response.status_code >= 400:
            raise RuntimeError(f'archive HTTP {response.status_code} at {path.split("?")[0]}; local data retained')
        return response.json()

    def args(self, **kwargs):
        base = dict(center='http://127.0.0.1', token_file=None, only=None, include_oversize=False,
                    core_only=False, clean_scratch=False)
        base.update(kwargs)
        return SimpleNamespace(**base)

    def make(self, name, files, *, rc=0, conclusion=True, state='pending_upload', error='', stop=None):
        work = self.base / 'work' / name
        work.mkdir(parents=True)
        record = self.proj / 'tests/glm5/result/routine' / name
        record.mkdir(parents=True)
        for fname, data in files.items():
            if data is not None:
                (work / fname).write_bytes(data)
        save_archive(work / 'archive-files.json', {'schema': 'research_test_files.v1', 'files': [
            {'path': n, 'role': ROLE[n], 'retention': 'core'} for n in files]})
        review = {'server_run_id': 'routine-' + name, 'script': 'tests/glm5/fixture.py',
                  'status': 'finished' if rc == 0 and conclusion and not stop else 'incomplete',
                  'archive_state': state, 'scratch': str(work), 'returncode': rc,
                  'started_at': '2026-11-25T00:00:00', 'conclusion': {'fixture': True} if conclusion else None}
        if error:
            review['archive_error'] = error
        if stop:
            review['stop_reason'] = stop
        save_archive(record / 'review.json', review)
        return record, work, review

    def register(self, run_id):
        p = self.store.preflight(plan(), self.actor)
        return self.store.start({'run_id': run_id, 'preflight_id': p['preflight_id'],
                                 'decision': 'independent_replication', 'reason': 'engineering fixture'}, self.actor)

    def finalize_on_server(self, run_id, work, files, status):
        artifacts = []
        for name in files:
            data = (work / name).read_bytes()
            value = hashlib.sha256(data).hexdigest()
            up = self.store.upload_init({'sha256': value, 'size': len(data)}, self.actor)
            if not up['available']:
                self.store.upload_chunk(up['upload_id'], 0, data, self.actor)
                self.store.upload_finish(up['upload_id'], self.actor)
            artifacts.append({'name': name, 'role': ROLE[name], 'retention': 'core',
                              'availability': 'uploaded', 'size': len(data), 'sha256': value})
        return self.store.finalize(run_id, {'status': status, 'summary': 'fixture', 'artifacts': artifacts}, self.actor)

    def row(self, name):
        return next(r for r in tool.plan(2 * 2**20) if r['record'] == name)

    # ---------- plan：分类只读、不需要凭据 ----------
    def test_plan_classes(self):
        self.make('ok', FULL)
        self.make('failed', FAILED, rc=1, conclusion=False)
        record, work, _ = self.make('closed', FAILED, rc=1, conclusion=False, state='missing_artifacts')
        self.register('routine-closed')
        run = self.finalize_on_server('routine-closed', work, FAILED, 'failed')
        save_archive(record / 'server-receipt.json', self.store.receipt('routine-closed'))
        record, work, _ = self.make('sync', FULL, state='pending')
        self.register('routine-sync')
        self.finalize_on_server('routine-sync', work, FULL, 'completed')
        save_archive(work / 'server-receipt.json', self.store.receipt('routine-sync'))
        self.make('lost', {**FULL, 'conclusion.json': None})
        self.make('big', {**FAILED, 'big.bin': b'x' * (3 * 2**20)}, rc=1, conclusion=False)
        record = self.proj / 'tests/glm5/result/routine/gone'   # 产物目录已不存在
        record.mkdir(parents=True)
        save_archive(record / 'review.json', {'server_run_id': 'routine-gone', 'scratch': str(self.base / 'removed'),
                                              'script': 'tests/glm5/fixture.py', 'status': 'incomplete',
                                              'archive_state': None, 'returncode': 1, 'conclusion': None})
        work = self.base / 'work' / 'rebuilt'
        work.mkdir()
        for n in FAILED:
            (work / n).write_bytes(FAILED[n])
        record = self.proj / 'tests/glm5/result/routine/rebuilt'
        record.mkdir(parents=True)
        save_archive(record / 'review.json', {'server_run_id': 'routine-rebuilt', 'scratch': str(work),
                                              'status': 'incomplete', 'archive_state': 'pending_upload',
                                              'returncode': 1, 'conclusion': None})
        rows = {r['record']: r for r in tool.plan(2 * 2**20)}
        self.assertEqual((rows['ok']['class'], rows['ok']['expected']), ('retryable', 'server_verified'))
        self.assertEqual((rows['failed']['class'], rows['failed']['expected']), ('retryable', 'missing_artifacts'))
        self.assertEqual(rows['failed']['outcome'], 'failed')
        self.assertEqual(rows['closed']['class'], 'closed')
        self.assertEqual(rows['sync']['class'], 'sync_only')
        self.assertEqual((rows['lost']['class'], rows['lost']['core_from'], len(rows['lost']['rebuilt_files'])),
                         ('core_only', 'scratch', 6))
        self.assertEqual(rows['big']['class'], 'oversize')
        self.assertEqual(rows['gone']['class'], 'unrecoverable')
        self.assertEqual((rows['rebuilt']['class'], rows['rebuilt']['expected']), ('retryable', 'missing_artifacts'))
        self.assertFalse((work / 'archive-files.rebuilt.json').exists())   # plan 不落盘
        self.assertEqual(self.uploads, 0)

    # ---------- retry：未定稿 → 上传定稿，状态按原始记录映射 ----------
    def test_retry_finalizes_an_unfinished_run(self):
        record, work, review = self.make('ok', FULL, error='archive HTTP 507 at /uploads; local data retained')
        self.register('routine-ok')
        code = tool.retry(tool.plan(2 * 2**20), self.args())
        self.assertEqual(code, 0)
        run = self.store.get('routine-ok')
        self.assertEqual((run['state'], run['archive_state']), ('completed', 'server_verified'))
        names = sorted(a['name'] for a in run['final']['artifacts'])
        self.assertEqual(names, sorted(FULL))
        after = json.loads((record / 'review.json').read_text(encoding='utf-8'))
        self.assertEqual((after['archive_state'], after['status']), ('server_verified', 'finished'))
        self.assertNotIn('archive_error', after)
        self.assertEqual(json.loads((record / 'server-receipt.json').read_text(encoding='utf-8'))['run_id'],
                         'routine-ok')
        self.assertEqual(tool.plan(2 * 2**20), [])   # 入库后不再出现在积压清单里

    def test_interrupted_and_failed_runs_keep_their_real_status(self):
        self.make('stopped', FULL, stop='budget')
        self.make('failed', FAILED, rc=1, conclusion=False)
        self.register('routine-stopped')
        self.register('routine-failed')
        tool.retry(tool.plan(2 * 2**20), self.args())
        self.assertEqual(self.store.get('routine-stopped')['state'], 'interrupted')
        run = self.store.get('routine-failed')
        self.assertEqual((run['state'], run['archive_state']), ('failed', 'missing_artifacts'))
        self.assertEqual(self.store.receipt('routine-failed')['missing_core_roles'], ['case_results', 'results'])

    # ---------- retry：服务器已有终态 ----------
    def test_already_archived_run_is_synced_without_reupload(self):
        record, work, _ = self.make('closed', FAILED, rc=1, conclusion=False, state='missing_artifacts')
        self.register('routine-closed')
        self.finalize_on_server('routine-closed', work, FAILED, 'failed')
        self.uploads = 0
        tool.retry(tool.plan(2 * 2**20), self.args())
        self.assertEqual(self.uploads, 0)
        self.assertEqual(len(self.store.revisions('routine-closed')['items']), 1)
        self.assertTrue((record / 'server-receipt.json').is_file())
        self.assertEqual(json.loads((record / 'review.json').read_text(encoding='utf-8'))['status'], 'incomplete')

    def test_local_new_file_becomes_a_revision_with_the_same_status(self):
        files = {**FULL, 'conclusion.json': b'partial results recovered'}   # 本地比服务器多 2 个文件
        record, work, _ = self.make('rev', files, rc=1)
        self.register('routine-rev')
        self.finalize_on_server('routine-rev', work, FAILED, 'failed')
        tool.retry(tool.plan(2 * 2**20), self.args())
        run = self.store.get('routine-rev')
        self.assertEqual((run['state'], run['archive_state']), ('failed', 'server_verified'))
        self.assertEqual(len(self.store.revisions('routine-rev')['items']), 2)
        self.assertEqual(len(self.store.get('routine-rev')['final']['artifacts']), 7)
        self.assertEqual(json.loads((record / 'review.json').read_text(encoding='utf-8'))['status'], 'incomplete')

    def test_different_server_status_is_left_alone(self):
        record, work, _ = self.make('conflict', FAILED, rc=1)
        self.register('routine-conflict')
        self.finalize_on_server('routine-conflict', work, FAILED, 'interrupted')
        self.uploads = 0
        tool.retry(tool.plan(2 * 2**20), self.args())
        self.assertEqual(self.uploads, 0)
        self.assertEqual(len(self.store.revisions('routine-conflict')['items']), 1)
        self.assertEqual(json.loads((record / 'review.json').read_text(encoding='utf-8'))['archive_state'],
                         'pending_upload')

    # ---------- retry：故障不丢数据 ----------
    def test_unregistered_run_is_reported_not_fabricated(self):
        record, _, _ = self.make('ghost', FULL)
        code = tool.retry(tool.plan(2 * 2**20), self.args())
        self.assertEqual(code, 1)
        after = json.loads((record / 'review.json').read_text(encoding='utf-8'))
        self.assertIn('HTTP 404', after['archive_error'])
        self.assertEqual(after['archive_state'], 'pending_upload')
        with self.assertRaises(FileNotFoundError):
            self.store.get('routine-ghost')   # 服务器上没有被补造出一条记录

    def test_space_shortage_stops_the_batch_and_keeps_local_files(self):
        record, work, _ = self.make('aa', FULL)
        self.make('zz', FULL)
        self.register('routine-aa')
        self.register('routine-zz')
        self.space_out = True
        code = tool.retry(tool.plan(2 * 2**20), self.args())
        self.assertEqual(code, 1)
        self.assertIsNone(self.store.get('routine-zz')['final'])
        after = json.loads((record / 'review.json').read_text(encoding='utf-8'))
        self.assertIn('507', after['archive_error'])
        self.assertTrue(all((work / n).is_file() for n in FULL))

    # ---------- retry：超大运行只传核心件与小文件 ----------
    def test_core_only_uploads_everything_except_heavy_fields(self):
        big = b'x' * (3 * 2**20)
        record, work, _ = self.make('big', {**FULL, 'big.bin': big})
        self.register('routine-big')
        with patch.object(tool, 'SMALL', 2**20):
            self.assertEqual(self.row('big')['class'], 'oversize')
            self.assertEqual(tool.retry(tool.plan(2 * 2**20), self.args()), 0)   # 不带开关只跳过，不传
            self.uploads = 0
            self.assertEqual(tool.retry(tool.plan(2 * 2**20), self.args(core_only=True)), 0)
        run = self.store.get('routine-big')
        self.assertEqual(run['archive_state'], 'server_verified')
        self.assertNotIn('big.bin', [a['name'] for a in run['final']['artifacts']])
        self.assertIn('big.bin', json.loads(run['final']['summary'])['not_archived']['files'][0]['path'])
        self.assertEqual((work / 'big.bin').read_bytes(), big)   # 本地原件不动


if __name__ == '__main__':
    unittest.main()

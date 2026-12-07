"""Project status contract, real publication and access boundaries in a test center."""
from contextlib import ExitStack
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy.center_app import create_app
from deploy import project_status_service as service
from deploy.storage_policy import checked_dir


class ProjectStatusTest(unittest.TestCase):
    path = '/api/research/project-status'
    token = 'isolated-project-status-test'

    @classmethod
    def setUpClass(cls):
        scratch = checked_dir(os.environ.get('AI2050_PROJECT_STATUS_TEST_DIR') or ROOT / 'tests/gpt5_temp/project_standard/status-test')
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {
            'AI2050_DIST_DIR': str(scratch / 'data'), 'AI2050_RESEARCH_DIR': str(scratch / 'research'),
            'AI2050_NATIVE_DIR': str(scratch / 'native'), 'AI2050_SNAPSHOT_DISABLE': '1',
            'AI2050_LOCAL_TOOLS': '0', 'AI2050_DEV': '1', 'AI2050_DIST_ADMIN_TOKEN': cls.token,
        }))
        cls.client = stack.enter_context(TestClient(create_app()))

    def status(self):
        response = self.client.get(self.path)
        self.assertEqual(response.status_code, 200, response.text[:500])
        self.assertEqual(response.headers['cache-control'], 'no-store')
        result = response.json()
        self.assertEqual(result['schema'], 'project_status.v1')
        self.assertEqual(datetime.fromisoformat(result['checked_at']).tzinfo, timezone.utc)
        return result

    def test_public_status_reads_without_publishing_mainline(self):
        with patch.object(service.MainlineStore, 'stored', return_value=None), patch.object(service.MainlineStore, 'ensure') as ensure:
            result = self.status()
            self.assertEqual(result['sources']['mainline']['state'], 'pending')
            self.assertIsNone(result['sources']['mainline']['value'])
            self.assertEqual(result['sources']['execution']['state'], 'ready')
            self.assertEqual(result['sources']['execution']['value']['total'], 0)
            ensure.assert_not_called()
        spec = self.client.get(self.path + '/standard').json()
        self.assertEqual(spec['schema'], 'project_standard.v1')
        self.assertEqual(spec['revision'], result['standard_revision'])
        self.assertEqual(len(spec['milestones']), 4)

    def test_science_identity_and_missing_source(self):
        seed = self.client.get('/api/research/mainline').json()
        state = self.status()['sources']['mainline']['value']
        self.assertEqual(state['revision'], seed['revision'])
        self.assertEqual(state['sequence'], seed['sequence'])
        self.assertEqual(len(state['scores']), 4)
        with patch.dict(service.SOURCES, {'packs': ('/api/research/data-catalog?type=datapacks', self.unavailable)}):
            sources = self.status()['sources']
            self.assertEqual(sources['packs']['state'], 'unavailable')
            self.assertIsNone(sources['packs']['value'])
            self.assertEqual(sources['execution']['state'], 'ready')
            self.assertNotIn('private fixture error', str(sources))

    def test_visibility_leases_and_online_totals(self):
        db = service.research_library.services()._db()
        now = time.time()
        work = [
            ('fixture-live','claimed',now+3600,None,None),
            ('fixture-expired','claimed',now-30,None,None),
            ('fixture-done','done',None,None,'public-fixture-result'),
            ('fixture-linked','claimed',now+3600,'fixture-work-unit','private-fixture-result'),
        ]
        with db:
            db.executemany('INSERT INTO tasks(task_id,status,lease_until,work_unit_id,result_sha) VALUES(?,?,?,?,?)', work)
            db.execute('INSERT INTO results(sha,uploaded_at) VALUES(?,?)', ('public-fixture-result',now-3*86400))
            db.executemany('INSERT INTO nodes(node_id,token_hash,last_seen) VALUES(?,?,?)',
                           [(f'fixture-node-{i}', 'isolated', now) for i in range(14)])
        try:
            public = self.status()
            self.assertEqual(public['sources']['nodes']['value']['online'], 14)
            execution = public['sources']['execution']['value']
            self.assertEqual(execution['scope'], 'public_templates')
            self.assertEqual((execution['total'], execution['running'], execution['completed']), (3,1,1))
            self.assertEqual(execution['audit_wait']['undated_tasks'], 0)
            self.assertAlmostEqual(execution['audit_wait']['oldest_known_seconds'], 3*86400, delta=15)
            self.assertNotIn('private-fixture-result', str(public))
            self.assertEqual(self.client.get(self.path + '/execution').status_code, 403)
            admin = self.client.get(self.path + '/execution', headers={'X-Admin-Token':self.token})
            self.assertEqual(admin.status_code, 200, admin.text[:600])
            self.assertEqual(admin.headers['cache-control'], 'private, no-store')
            value = admin.json()
            self.assertEqual(value['scope'], 'linked_work_units')
            self.assertEqual((value['total'], value['running'], value['uploaded'], value['awaiting_audit']), (1,1,1,1))
            self.assertEqual(value['audit_wait'], {'oldest_known_seconds':None, 'undated_tasks':1})
            self.assertNotIn('private-fixture-result', admin.text)
            with db:
                db.execute('UPDATE results SET uploaded_at=? WHERE sha=?', (now+3600,'public-fixture-result'))
            self.assertEqual(self.status()['sources']['execution']['value']['audit_wait'],
                             {'oldest_known_seconds':None,'undated_tasks':1})
            with db:
                db.execute('INSERT INTO audits(result_sha,status) VALUES(?,?)', ('public-fixture-result','accepted'))
            after = self.status()['sources']['execution']['value']
            self.assertEqual(after['awaiting_audit'], 0)
            self.assertEqual(after['audit_wait'], {'oldest_known_seconds':None,'undated_tasks':0})
        finally:
            with db:
                db.execute('DELETE FROM audits WHERE result_sha=?', ('public-fixture-result',))
                db.execute('DELETE FROM results WHERE sha=?', ('public-fixture-result',))
                db.execute("DELETE FROM tasks WHERE task_id LIKE 'fixture-%'")
                db.execute("DELETE FROM nodes WHERE node_id LIKE 'fixture-node-%'")

    @staticmethod
    def unavailable():
        raise OSError('private fixture error')


if __name__ == '__main__':
    unittest.main()

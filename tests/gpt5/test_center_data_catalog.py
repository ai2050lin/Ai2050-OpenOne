"""Verify data catalog endpoints in an isolated center, using the existing native archives read-only."""
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import sys
import tarfile
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy.center_app import create_app
from deploy import data_catalog_service as catalog_service
from deploy.workspace_mlp_pack import validate as validate_display
from deploy.storage_policy import checked_dir


API = '/api/research/data-catalog'
SNAPSHOT = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'
DISPLAY = 'workspace_mlp_display_manifest.v1'


class CatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = checked_dir(ROOT / 'tests/gpt5_temp/center_data_catalog/route-test')
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {
            'AI2050_DIST_DIR': str(scratch / 'data'), 'AI2050_NATIVE_DIR': str(scratch / 'census'),
            'AI2050_RESEARCH_DIR': str(scratch / 'research'), 'AI2050_WORKSPACE_DIR': str(scratch / 'workspace'),
            'AI2050_NATIVE_MLP_ROOT': str(scratch / 'native'), 'AI2050_QWEN14_MLP_DIR': '',
            'AI2050_DEV': '1', 'AI2050_DIST_ADMIN_TOKEN': 'isolated-center-catalog-test',
            'AI2050_SNAPSHOT_DISABLE': '1', 'AI2050_LOCAL_TOOLS': '0',
        }))
        cls.client = stack.enter_context(TestClient(create_app()))

    def get(self, path, **kwargs):
        response = self.client.get(path, **kwargs)
        self.assertEqual(response.status_code, 200, response.text[:700])
        return response

    def test_public_directory_sections_and_access(self):
        response = self.get(API, params={'limit': 0})
        document = response.json()
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        self.assertEqual(document['schema'], 'center_data_catalog.v1')
        types = {part['type']: part for part in document['types']}
        self.assertEqual(set(types), set(catalog_service.registry()['types']))
        self.assertEqual(types['workspace']['state'], 'available')
        self.assertGreaterEqual(types['workspace']['counts']['models'], 2)
        self.assertEqual(types['goodfire_mlp']['state'], 'empty')
        self.assertGreater(types['goodfire_records']['counts']['records'], 0)
        self.assertEqual(types['language']['state'], 'partial')
        self.assertFalse(any(item['state'] == 'unavailable' for item in types.values()), types)
        for key in ('admin_storage', 'test_archive'):
            self.assertEqual(types[key]['state'], 'restricted')
            self.assertIsNone(types[key]['counts'])
            self.assertEqual(types[key]['items'], [])
        self.assertTrue(all(not item['items'] for item in types.values()))
        self.assertNotIn(os.environ['AI2050_DIST_DIR'], response.text)

    def test_native_goodfire_and_workbench_links(self):
        with patch.dict(os.environ, {
            'AI2050_NATIVE_MLP_ROOT': str(ROOT / 'tests/glm5/result/goodfire_middle_20261113_v2'),
            'AI2050_QWEN14_MLP_DIR': str(ROOT / 'tests/glm5/result/qwen14_client_v2/native'),
        }):
            result = self.get(API, params={'type': 'goodfire_mlp', 'limit': 30}).json()['types'][0]
            workbench = [row for row in result['items'] if row['surface'] == 'workspace']
            self.assertEqual(result['counts']['workspace_runs'], 2)
            self.assertTrue(all(row['model_snapshot'] == SNAPSHOT for row in workbench))
            late = next(row for row in workbench if 39 in row['blocks'])
            self.assertEqual(late['package_format'], 'qwen14_mlp_manifest.v2')
            self.assertEqual(late['width'], 17408)
            self.assertIn(late['revision'], {row['revision'] for row in self.get(late['href']).json()['runs']})
            self.assertTrue(any(row['surface'] == 'full_native' and row['model'] == 'Qwen3-4B'
                                for row in result['items']))

    def test_format_registry_and_real_display_manifest(self):
        details = self.get(API + '/formats').json()['formats']
        known = {row['id'] for row in details}
        for info in catalog_service.registry()['types'].values():
            self.assertTrue(set(info['formats']) <= known)
        for row in details:
            document = self.get(row['href']).json()
            self.assertEqual(document['id'], row['id'])
            self.assertTrue(document['fields'] and document['reference'])
            self.assertTrue((ROOT / document['reference']).is_file(), document['reference'])
        format_doc = self.get(f'{API}/formats/{DISPLAY}').json()
        package = ROOT / 'tests/gpt5/result/qwen14_goodfire_3d_display/qwen14-goodfire-display-b27.tar.gz'
        with tarfile.open(package, 'r|gz') as tar:
            first = tar.next()
            self.assertEqual(first.name, 'manifest.json')
            manifest = json.load(tar.extractfile(first))
        self.assertEqual(set(format_doc['json_schema']['required']), set(manifest))
        self.assertEqual(format_doc['json_schema']['properties']['model_snapshot']['const'], SNAPSHOT)
        self.assertEqual(len(validate_display(manifest)), 7)

    def test_extra_pack_can_be_visible_without_a_main_pack(self):
        import datapack as dp

        center = catalog_service.research_library.services()
        scope = center.public_cache_scope()
        extra_id = 'tm:CATALOG-ISOLATED-FIXTURE'
        path = dp.extra_file(center._DATA_DIR, extra_id, scope=scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps({'schema': 'datapack_extra.v1', 'id': extra_id, 'version': 'fixture', 'entries': {}}).encode()
        path.write_bytes(gzip.compress(body))
        try:
            dp._write_extras(center._DATA_DIR, {extra_id: {'id': extra_id, 'version': 'fixture'}}, scope=scope)
            section = self.get(API, params={'type': 'datapacks'}).json()['types'][0]
            self.assertEqual(section['counts'], {'main_packs': 0, 'extra_packs': 1})
            self.assertEqual(section['items'][0]['id'], extra_id)
            self.get(f'/api/platform/datapack/extra/{extra_id}')
        finally:
            path.unlink()
            (path.parent.parent / 'extras.json').unlink(missing_ok=True)

    def test_failed_source_is_distinct_from_empty_and_filter_is_lazy(self):
        untouched = Mock(side_effect=AssertionError('Filtered provider was read'))
        with patch.dict(catalog_service.PROVIDERS, {'goodfire_mlp': untouched}):
            other = self.get(API, params={'type': 'workspace', 'limit': 1}).json()['types'][0]
            self.assertEqual(len(other['items']), 1)
            self.assertTrue(other['has_more_items'])
        untouched.assert_not_called()
        with patch.dict(catalog_service.PROVIDERS, {'goodfire_mlp': self.failed_source}):
            source = self.get(API, params={'type': 'goodfire_mlp'}).json()['types'][0]
            self.assertEqual(source['state'], 'unavailable')
            self.assertIsNone(source['counts'])
            self.assertNotIn('sensitive fixture', str(source))
        self.assertEqual(self.client.get(API, params={'type': 'unknown'}).status_code, 404)
        self.assertEqual(self.client.get(API, params={'limit': 101}).status_code, 422)
        self.assertEqual(self.client.get(API + '/formats/unknown').status_code, 404)

    @staticmethod
    def failed_source():
        raise OSError('sensitive fixture')


if __name__ == '__main__':
    unittest.main()

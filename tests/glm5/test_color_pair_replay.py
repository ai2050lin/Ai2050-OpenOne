"""Audit the real old red/blue pair through the production serialization contract."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from deploy import workspace_evidence as evidence, workspace_service as service
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest, file_sha
from color_pair_publication import publication


SOURCE = ROOT / 'tests/glm5/result/long_color_binding_14b_v1/run-storage/scratch/routine/run-p9ydtqc5'
RUN = 'routine-run-p9ydtqc5-1795591507875018600'
CASES = ('lc-discovery-000-0', 'lc-discovery-000-1')
SHARD = 'native-discovery-000.npz'
GRAD = ROOT/'tests/glm5/result/color_atlas_gradient_14b_v2/run-storage/scratch/routine/run-jp_rlc2n'
GRAD_RUN = 'routine-run-jp_rlc2n-1795595211402144600'
GRAD_CASES = ('cg-confirm-000-0','cg-confirm-000-1')
GRAD_SHARD = 'attribution-confirm.npz'
CAUSAL = ROOT/'tests/glm5/result/color_atlas_mlp_causal_14b_v1/run-storage/scratch/routine/run-8gom4dwt'
MATCHED_CAUSAL = ROOT/'tests/glm5/result/color_atlas_mlp_causal_14b_v2/run-storage/scratch/routine/run-wf0sthcy'


class LocalArchive:
    """Exercise verified-state API with a local fixture; this does not issue a center receipt."""

    def __init__(self, source=SOURCE, run=RUN, cases=CASES, shard=SHARD):
        self.source,self.run,self.cases,self.shard=source,run,cases,shard
        self.plan = json.loads((source / 'protocol.json').read_bytes())
        self.snapshot = self.plan['acquisition']['model_snapshot']
        causal = self.plan['analysis']['method_version'].startswith('color-atlas-mlp-causal.')
        location = (36,self.plan['analysis']['selection']['candidate'][0],'mlp') if causal else (29,10,'attn')
        self.entries = publication(run,self.snapshot,*cases,shard,*location)['archives']
        self.paths = {}
        artifacts = []
        for role,name in {'questions':'questions.jsonl','case_results':'case_results.jsonl',
                          'results':'conclusion.json','native_field':shard}.items():
            path = source / name
            sha = file_sha(path)
            self.paths[sha] = path
            artifacts.append(dict(role=role, name=name, sha256=sha, size=path.stat().st_size, availability='uploaded'))
        self.receipt = {'artifacts': artifacts, 'receipt_sha256': digest(['local engineering fixture', artifacts])}
        self.record = {'archive_state': 'server_verified', 'state': 'completed', 'plan': self.plan, 'receipt': self.receipt}
        registry = service.read(service.SEED / 'catalog.json')
        self.model = next(row for row in registry['models'] if row.get('model_snapshot') == self.snapshot)

    def get(self, run):
        if run != self.run:
            raise FileNotFoundError(run)
        return self.record

    def download(self, sha):
        try:
            return self.paths[sha]
        except KeyError as exc:
            raise FileNotFoundError(sha) from exc

    def entry_for(self, key, identity, visibility):
        return None, next(entry for entry in self.entries if entry['id'] == identity and entry['visibility'] == visibility)


def intervention_archive(source):
    run = json.loads((source/'conclusion.json').read_bytes())['run_id']
    with (source/'case_results.jsonl').open(encoding='utf-8') as cases:
        pair = tuple(json.loads(next(cases))['case_id'] for _ in range(2))
    return LocalArchive(source,run,pair,'native-confirm.npz')


@unittest.skipUnless((SOURCE/SHARD).is_file(), 'real color archive required for replay acceptance')
class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = LocalArchive()

    def test_real_pair_positions_dimensions_and_raw_bits(self):
        import base64

        archive = self.archive
        from deploy.workspace_color_replay import load_rows
        questions = load_rows(SOURCE / 'questions.jsonl', CASES)
        with (patch.object(service, 'archive', return_value=archive),
              patch.object(service, 'entry_for', archive.entry_for),
              patch.object(service, 'lookup_model', return_value=archive.model),
              np.load(SOURCE / SHARD) as raw):
            for entry, question in zip(archive.entries, questions, strict=True):
                identity = entry['id']
                manifest = service.manifest(identity, 'private')
                self.assertEqual(manifest['caseId'], question['case_id'])
                self.assertEqual(manifest['comparison']['expected'], question['expected'])
                self.assertEqual(manifest['comparison']['partner'], entry['partner'])
                self.assertEqual([r['position'] for r in manifest['rows']], [*question['token']['slots'], question['token']['read']])
                self.assertEqual([r['tokenId'] for r in manifest['rows']], [
                    question['token']['ids'][r['position']] for r in manifest['rows']])
                idx = np.flatnonzero(raw['case_ids'] == question['case_id']).item()
                heads, mlp = raw['head_z'][idx], raw['activation'][idx]
                for block in range(40):
                    field = service.observation_block(identity, 'private', block, 'query')
                    for name, expected in [('head_z', heads[block]), ('mlp_activation', mlp[block])]:
                        np.testing.assert_array_equal(
                            np.frombuffer(base64.b64decode(field['fields'][name]), dtype='<u2'),
                            expected.ravel())
                    self.assertEqual(len(field['regionMass'][0]), 40)
                source = service.observation_block(identity, 'private', 29, 'source-0')
                self.assertNotIn('head_z', source['fields'])
                self.assertNotIn('mlp_activation', source['fields'])
                self.assertIn('head_k', source['fields'])

    def test_pending_and_wrong_identity_do_not_generate_a_replay(self):
        archive = self.archive
        first = archive.entries[0]
        with patch.object(service, 'archive', return_value=archive), patch.object(service, 'lookup_model', return_value=archive.model):
            with patch.dict(archive.record, {'archive_state': 'pending'}):
                with self.assertRaises(FileNotFoundError):
                    service.read_private(first)
            with self.assertRaises(ValueError):
                service.read_private({**first, 'partnerCaseId': 'lc-discovery-001-1'})

    def test_evidence_search_binds_legacy_color_case_and_real_measure_coverage(self):
        archive = self.archive
        with (patch.object(service, 'archive', return_value=archive),
              patch.object(service, 'registry', return_value={r['id']: (None,r) for r in archive.entries}),
              patch.object(service, 'lookup_model', return_value=archive.model)):
            refs = evidence.observation_refs('private')
            record = {'run_id': RUN, 'snapshot': archive.snapshot, 'case_id': CASES[0], 'coverage': []}
            evidence.attach_readouts(record, refs, require_trace=True)
        self.assertEqual(record['coverage'], ['native'])
        reading = record['readouts']
        self.assertEqual(len(reading), 3)
        self.assertFalse(evidence.target_matches(record, 'B29/U17407', reading[:2]))
        self.assertTrue(evidence.target_matches(record, 'B29/U17407', reading[2:]))
        self.assertFalse(evidence.target_matches(record, 'B29/U17408', reading[2:]))

    def test_verified_gradient_replay_preserves_exact_prediction_terms(self):
        import base64

        if not (GRAD/'server-receipt.json').is_file():
            self.skipTest('the completed gradient archive is not available locally')
        archive=LocalArchive(GRAD,GRAD_RUN,GRAD_CASES,GRAD_SHARD)
        ref=archive.entries[0]['id']
        with (patch.object(service, 'archive', return_value=archive),
              patch.object(service, 'entry_for', archive.entry_for),
              patch.object(service, 'lookup_model', return_value=archive.model),
              np.load(archive.source/archive.shard) as raw):
            manifest=service.manifest(ref,'private')
            self.assertTrue(manifest['comparison']['hasAttribution'])
            self.assertEqual(manifest['rows'][0]['blocks'],{})
            for block,kind in ((29,'head'),(36,'mlp')):
                field=service.observation_block(ref,'private',block,'query')
                self.assertEqual(field['dtypes'][kind+'_attribution'],'float32')
                decoded=np.frombuffer(base64.b64decode(field['fields'][kind+'_attribution']),dtype='<f4')
                a,g=raw[kind+'_activation'],raw[kind+'_gradient']
                np.testing.assert_array_equal(decoded,((a[1]-a[0])*g[0]).ravel())

    def test_native_intervention_replay_preserves_joint_delta_and_result(self):
        import base64

        available = [source for source in (CAUSAL,MATCHED_CAUSAL) if (source/'server-receipt.json').is_file()]
        if not available:
            self.skipTest('the completed intervention archive is not available locally')
        for source in available:
            archive=intervention_archive(source)
            ref=archive.entries[0]['id']
            with (self.subTest(source=source.name), patch.object(service, 'archive', return_value=archive),
                  patch.object(service, 'entry_for', archive.entry_for),
                  patch.object(service, 'lookup_model', return_value=archive.model),
                  np.load(archive.source/archive.shard) as raw):
                manifest=service.manifest(ref,'private')
                effects=manifest['comparison']['caseEffects']
                self.assertIn('joint',effects['loss'])
                state=json.loads((source/'conclusion.json').read_bytes())['causal']['confirm']['passed']
                self.assertIs(effects['passed'],state)
                field=service.observation_block(ref,'private',36,'query')
                before,edited=raw['activation'][0,[0,3]]
                self.assertEqual(field['dtypes']['mlp_intervention'],'float32')
                np.testing.assert_array_equal(
                    np.frombuffer(base64.b64decode(field['fields']['mlp_intervention']),dtype='<f4'),edited-before)


def browser_fixture(target, gradient, causal):
    checked_dir(target.parent, 4 * 2**20, operation='真实颜色原题浏览器验证')
    if causal:
        source=MATCHED_CAUSAL if (MATCHED_CAUSAL/'server-receipt.json').is_file() else CAUSAL
        fixture=intervention_archive(source)
    else:
        fixture = LocalArchive(GRAD,GRAD_RUN,GRAD_CASES,GRAD_SHARD) if gradient else LocalArchive()
    with (patch.object(service, 'archive', return_value=fixture),
          patch.object(service, 'entry_for', fixture.entry_for),
          patch.object(service, 'lookup_model', return_value=fixture.model)):
        manifests = {row['id']: service.manifest(row['id'], 'private') for row in fixture.entries}
        keys = ((36,'query'),) if causal else ((29,'query'),(36,'query')) if gradient else ((29,'source-0'),(29,'source-1'),(29,'query'))
        blocks = {row['id']: {f'{block}:{site}':service.observation_block(row['id'],'private',block,site)
                              for block,site in keys} for row in fixture.entries}
    from deploy.workspace_color_replay import load_rows
    raw_cases = ''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in load_rows(fixture.source/'case_results.jsonl', fixture.cases))
    raw_bytes = raw_cases.encode()
    record = {**fixture.record, 'id': fixture.run, 'decision': 'new_acquisition', 'final': {'summary':'本地真实回放验收'},
              'receipt': {'artifacts': [{'role':'case_results','availability':'uploaded','name':'case_results.jsonl',
                                          'sha256':hashlib.sha256(raw_bytes).hexdigest(), 'size':len(raw_bytes)}]}}
    save(target, {'label': 'real local arrays; engineering fixture without production receipt',
                  'gradient':gradient,'causal':causal,'model': fixture.model,
                  'archives': fixture.entries, 'manifests': manifests, 'blocks': blocks,
                  'run': record, 'cases': raw_cases})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser-fixture', type=Path)
    parser.add_argument('--gradient', action='store_true')
    parser.add_argument('--causal', action='store_true')
    args, rest = parser.parse_known_args()
    if args.browser_fixture:
        browser_fixture(args.browser_fixture,args.gradient,args.causal)
    else:
        unittest.main(argv=[sys.argv[0], *rest])

"""Exercise the evidence index using the real private preparation and measurement receipts."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from deploy import workspace_evidence as evidence
from shared.dist_protocol.test_archive import file_sha


RESULT = Path(__file__).resolve().parent/'result'
PREP = RESULT/'status_margin_prospective_v1'
MEASURED = RESULT/'routine-work/run-sysdtld3'
DIAGNOSTIC = RESULT/'status_boundary_failure_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


class ReceiptIndex:
    def __init__(self):
        self.runs = []
        self.files = {}
        for folder,registration in ((MEASURED,read(DIAGNOSTIC/'workflow-readback.json')['confirmation']),
                (PREP,read(PREP/'registration.json')),(DIAGNOSTIC,read(DIAGNOSTIC/'registration.json'))):
            receipt = read(folder/'server-receipt.json')
            assert receipt['readback_verified'] and receipt['run_id']==registration['id']
            self.runs.append(dict(registration,plan=read(folder/'protocol.json'),receipt=receipt,
                                  state='completed',archive_state=receipt['archive_state'],final={}))
            for obj in receipt['artifacts']:
                path = folder/obj['name']
                assert file_sha(path)==obj['sha256']
                self.files[obj['sha256']] = path

    def search_inventory(self):
        return self.runs

    def get(self,run_id):
        for run in self.runs:
            if run['id']==run_id:
                return run
        raise FileNotFoundError(run_id)

    def download(self,sha):
        return self.files[sha]


class ProspectiveEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all((folder/'server-receipt.json').is_file() for folder in (MEASURED,PREP,DIAGNOSTIC)):
            raise unittest.SkipTest('requires the three private status-study archives')
        cls.source = ReceiptIndex()

    def rows(self,store):
        omissions = Counter()
        with patch.object(evidence.workspace,'archive',return_value=store),patch.object(evidence,'observation_refs',return_value={}):
            rows = list(evidence.private_rows(omissions,{}))
        return [r for r in rows if r['source']=='case'],omissions

    def test_four_forecasts_and_observation_per_case(self):
        rows,omissions = self.rows(self.source)
        self.assertFalse(omissions)
        measured = [r for r in rows if r['method']=='status-prefix-prospective-v1']
        self.assertEqual(len(measured),384)
        self.assertTrue(all(r['output'] and len(r['comparisons'])==4 and not r.get('readouts') for r in measured))
        self.assertEqual(sum('长度上限' in r['counter'] for r in measured),11)
        actual = {r['case_id']:r for r in map(json.loads,(MEASURED/'case_results.jsonl').read_bytes().splitlines())}
        frozen = {r['case_id']:r for r in map(json.loads,(PREP/'predictions.private.jsonl').read_bytes().splitlines())}
        for r in measured:
            observed,predicted = actual[r['case_id']],frozen[r['case_id']]
            self.assertEqual(r['unit_observation']['values'],{k:observed[k] for k in ('G','H','U','A')})
            back = predicted['backup']
            self.assertEqual(r['actual_backup_margin'],observed['color_scores'][back]-observed['color_scores']['绿'])
            self.assertEqual(r['output'],observed['answer'])
            for comp in r['comparisons']:
                vec = predicted['forecast'][comp['method']]
                self.assertEqual(comp['predicted_backup_margin'],vec[('蓝','黄').index(back)])
                self.assertEqual(comp['predicted_color'],max(zip(('绿','蓝','黄'),(0,*vec[:2])),key=lambda item:item[1])[0])
        proposed = [r for r in rows if r['method']=='status-prefix-prospective-preparation-v1']
        self.assertEqual(len(proposed),384)
        self.assertTrue(all(not r['output'] and 'case' not in r['coverage'] for r in proposed))
        paired = [r for r in rows if r['method']=='status-boundary-failure-v1']
        self.assertEqual(len(paired),192)
        self.assertTrue(all(r['output'] and 'comparisons' not in r for r in paired))

    def test_mismatched_seal_keeps_observation_without_forecast(self):
        for fault in ('receipt','snapshot','time','forecast-hash','missing-parent'):
            with self.subTest(fault=fault):
                store = deepcopy(self.source)
                measured,parent = store.runs[:2]
                if fault=='receipt':
                    parent['receipt']['receipt_sha256']='0'*64
                elif fault=='snapshot':
                    parent['plan']['acquisition']['model_snapshot']='0'*64
                elif fault=='time':
                    measured['created']=parent['receipt']['verified_at']
                elif fault=='forecast-hash':
                    measured['plan']['analysis']['selection']['forecast_sha256']='0'*64
                else:
                    del store.runs[1]
                rows,omissions = self.rows(store)
                observed = [r for r in rows if r['method']=='status-prefix-prospective-v1']
                self.assertEqual(len(observed),384)
                self.assertTrue(all(r['output'] and 'comparisons' not in r for r in observed))
                self.assertGreater(omissions['identity'],0)

    def test_unmatched_case_and_missing_scores_are_never_zero_filled(self):
        raw = json.loads((MEASURED/'case_results.jsonl').read_bytes().splitlines()[0])
        pred = json.loads((PREP/'predictions.private.jsonl').read_bytes().splitlines()[0])
        self.assertIsNotNone(evidence.prospective_comparisons(raw,pred))
        for changed in (dict(pred,input_sha256='bad'),dict(pred,family='wrong'),dict(pred,forecast={})):
            self.assertIsNone(evidence.prospective_comparisons(raw,changed))
        self.assertIsNone(evidence.prospective_comparisons(dict(raw,color_scores={}),pred))

    def test_public_search_does_not_open_private_archives(self):
        with patch.object(evidence.workspace,'archive',side_effect=AssertionError('private archive access')):
            result = evidence.search(q='pf001-off-N',source='case',authorized=False)
        self.assertFalse(any(r['visibility']=='private' for r in result['items']))

    def test_token_position_search_returns_only_the_bound_scalar(self):
        q = json.loads((MEASURED/'questions.jsonl').read_bytes().splitlines()[0])
        keys = dict(q=q['case_id'],target='B39/U16269',source='case',token_id=q['input_ids'][-1],authorized=True)
        with patch.object(evidence.workspace,'archive',return_value=self.source):
            yes = evidence.search(**keys,position=q['readout'])
            no = evidence.search(**keys,position=q['readout']-1)
        self.assertEqual([r['case_id'] for r in yes['items']],[q['case_id']])
        self.assertFalse(no['items'])
        self.assertNotIn('native',yes['items'][0]['coverage'])


if __name__=='__main__':
    unittest.main()

"""Isolated CPU checks of switch scoring and exact BF16 storage; no scientific output."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import balanced_status_run as run


class BalancedStatusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (run.OUT/'server-receipt.json').is_file():
            raise unittest.SkipTest('requires private frozen panel')
        cls.qs=run.prior.lines(run.OUT/'questions.jsonl')
        cls.preds=run.prior.lines(run.OUT/'predictions.private.jsonl')

    def fixture(self):
        return [dict(q,answer=p['methods']['role_address']['color'],ended=True,
            color_scores={'绿':1.,'蓝':2.,'黄':3.}) for q,p in zip(self.qs,self.preds,strict=True)]

    def test_planted_switch_predictions_pass_in_each_frame(self):
        pairs,summary=run.panel.score(self.qs,self.fixture(),self.preds)
        self.assertEqual(len(pairs),432)
        self.assertEqual(summary['overall'],'passed')
        for v in summary['frames'].values():
            self.assertEqual(v['methods']['role_address']['confusion_actual_rows_predicted_columns'],[[120,0],[0,96]])
            self.assertEqual(v['methods']['role_address']['exact_rows'],432)

    def test_format_limits_and_rule_errors(self):
        rows=self.fixture()
        for q,r in zip(self.qs,rows,strict=True):
            r['answer']=q['role_colors'][0 if q['status']=='生效' else 2]
            if q['frame']==run.panel.BODIES[0] and q['status']=='失效':
                r.update(ended=False,answer='红')
        _,summary=run.panel.score(self.qs,rows,self.preds)
        a,b=[summary['frames'][f] for f in run.panel.BODIES]
        self.assertEqual(a['unclassified'],216)
        self.assertIsNone(a['methods']['role_address']['balanced_accuracy'])
        self.assertEqual(b['valid_stay_switch'],[0,216])
        self.assertEqual(b['rule_consistent'],0)
        self.assertEqual(summary['overall'],'inconclusive')

    def test_input_identity_failure(self):
        rows=self.fixture()
        rows[0]['input_sha256']='different'
        with self.assertRaises(AssertionError):
            run.panel.score(self.qs,rows,self.preds)

    def test_bf16_lossless_and_float_roundoff_rejected(self):
        import torch
        t=torch.tensor([[-2.125,0.,1.125]],dtype=torch.bfloat16)
        self.assertTrue(np.array_equal(run.first_bits(t.float().numpy()),t.view(torch.uint16).numpy()))
        with self.assertRaises(ValueError):
            run.first_bits(np.array([1.001],np.float32))

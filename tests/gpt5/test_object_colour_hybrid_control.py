"""CPU-only engineering checks for the proposed transport control selector."""
from pathlib import Path
import json
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_colour_hybrid_control import bf16, select_control, widen
from object_colour_route_reflect import D, MID, PILOT, digest, read


class HybridControlTests(unittest.TestCase):
    def setUp(self):
        self.base = np.ones(5120, dtype=np.float32)
        self.original = bf16(self.base)

    def endpoint(self, positions, amount):
        changed = self.base.copy()
        changed[positions] += amount
        return bf16(changed)

    def test_reflection_keeps_each_absolute_coordinate(self):
        blocked = self.endpoint(list(range(8)), .03125)
        result = select_control(self.original, blocked, self.original, seed=1)
        self.assertEqual(result.mode, 'reflection')
        self.assertEqual(result.cosine, 0.)
        self.assertTrue(np.array_equal(np.abs(widen(result.endpoint) - self.base),
                                       np.abs(widen(blocked) - self.base)))

    def test_dominant_coordinate_requires_true_rotation(self):
        blocked = self.endpoint([0], .125)
        aligned = self.endpoint([173], .125)
        misaligned = self.endpoint([174], .125)
        fallback = select_control(self.original, blocked, aligned, seed=1)
        self.assertEqual(fallback.mode, 'rotation')
        self.assertEqual(fallback.reflection_status, 'impossible_energy')
        self.assertTrue(np.array_equal(fallback.endpoint, aligned))
        rejected = select_control(self.original, blocked, misaligned, seed=1)
        self.assertEqual(rejected.mode, 'unmatched')
        self.assertIsNone(rejected.endpoint)

    def test_zero_and_wrong_shape(self):
        result = select_control(self.original, self.original, self.original, seed=1)
        self.assertEqual(result.mode, 'zero')
        self.assertTrue(np.array_equal(result.endpoint, self.original))
        with self.assertRaises(ValueError):
            select_control(self.original, self.original[:8], self.original, seed=1)

    @unittest.skipUnless((D / 'closeout.json').is_file(), 'Archived engineering fixtures unavailable')
    def test_regression_on_the_already_reported_eight_edge_sites(self):
        questions = [json.loads(line) for line in (D / 'questions.jsonl').read_text('utf8').splitlines()]
        by_case = {q['case_id']:i for i,q in enumerate(questions)}
        mids = {q['case']:q['site_index'] for q in read(MID/'scale-proofs.json')}
        records = (json.loads(line) for line in (D / 'sites.jsonl').read_text('utf8').splitlines())
        sites = [r for r in records if r['prior_failure'] or r['state']=='impossible_energy']
        self.assertEqual(len(sites), 8)
        with np.load(PILOT/'calibration-fields.npz',allow_pickle=False) as old, \
             np.load(MID/'site-fields.npz',allow_pickle=False) as middle, \
             np.load(D/'reflected-endpoints.npz',allow_pickle=False) as existing:
            endpoints = existing['endpoints']
            for row in sites:
                case=row['case']; arm=row['early_arm']
                source=(middle[f'site_{mids[case]}_endpoints'] if row['prior_failure']
                        else old[f'{by_case[case]}_{arm}_endpoints'][row['layer']])
                key={k:row[k] for k in ('case','noun','request','early_arm','layer','position','panel','prior_failure')}
                with self.subTest(case=case, layer=row['layer']):
                    actual = select_control(*source, seed=int(digest(key)[:15],16))
                    if row['prior_failure']:
                        self.assertEqual(actual.mode,'reflection')
                        self.assertTrue(np.array_equal(actual.endpoint,endpoints[row['field_row']]))
                    else:
                        self.assertEqual(actual.mode,'rotation')
                        self.assertTrue(np.array_equal(actual.endpoint,source[2]))


if __name__ == '__main__':
    unittest.main()

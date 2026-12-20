"""New forms must remain separate from the old fits and expose all guards."""
import unittest
import p4457_transfer2 as t
import p4457_transfer2_score as sc
from p4457_transfer import np

class Test(unittest.TestCase):
    def test_frozen_outputs(self):
        restored=sc.detectors(sc.train(),True)
        self.assertEqual(len(restored),12)
        self.assertTrue(all(r.shape==(640,160) for r in restored.values()))

    def test_questions(self):
        q=t.questions()
        self.assertEqual(len(q['cases']),832)
        self.assertEqual(len(set(r['noun'] for r in q['cases'][192:])),80)
        for r,j in zip(q['cases'][192:],sc.identity(),strict=True):
            self.assertEqual(j,(r['item']-24)*2+r['role'])
    def test_guard(self):
        y=np.concatenate([sc.identity(),sc.identity(),np.full(640,-1)])
        x=(y[:,None]==np.arange(160)).astype(float)
        self.assertTrue(sc.test_detector(x,y)['all_ok'].all())
        x[-1,10]=-.11
        self.assertFalse(sc.test_detector(x,y)['all_ok'][10])
        self.assertTrue(sc.test_detector(x,y)['new_ok'][10])
        x[640,0]=0
        self.assertFalse(sc.test_detector(x,y)['new_ok'][0])
        self.assertTrue(sc.test_detector(x,y)['old_ok'][0])
    def test_gate(self):
        q=t.questions()
        with self.assertRaises(ValueError):t.gate(q,{'scores':np.zeros((832,16))})

if __name__=='__main__':unittest.main()

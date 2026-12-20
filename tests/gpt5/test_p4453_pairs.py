"""Isolated checks of ordering, scoring, row offsets, and disjoint-genus fitting."""
import unittest
from fractions import Fraction as F
import itertools
import numpy as np
import p4453_pairs as a


class Rules(unittest.TestCase):
    def test_cycle_matches_permutations(self):
        rng=np.random.default_rng(4453)
        for _ in range(36):
            rows=[(i,int(u),int(v)) for i,(u,v) in enumerate(rng.integers(-1,5,size=(18,2)))]
            brute=min(sum(p[u]<p[v] for i,u,v in rows if min(u,v)>=0)
                      for p in itertools.permutations(range(5)))
            check=a.order_bound(rows,True)
            self.assertEqual(check['minimum_errors'],brute)
            self.assertEqual(bool(check['cycle']),brute>0)

    def test_duplicate_conflict_and_noncolours(self):
        rows=[(0,2,3),(1,2,3),(2,3,2),(3,-1,2),(4,0,0)]
        z=a.order_bound(rows)
        self.assertEqual((z['valid'],z['maximum'],z['same'],z['an_optimal_drop']),(4,3,[4],[2]))
        self.assertIsNone(a.order_bound([(0,-1,0)])['feasible'])
        self.assertEqual(a.winner(np.array([1.,1.,0.])), -1)

    def test_contrast_even_with_offsets(self):
        rows=[dict(item=0,length=2,scores=[[5,1],[1,5]]),dict(item=1,length=2,scores=[[1,5],[5,1]])]
        result=a.contrast(rows,['green','red'])
        self.assertEqual(F(result['all']['min_max_error_bound']),2)
        rows[0]['scores'][0]=[105,101]
        self.assertEqual(a.contrast(rows,['green','red']),result)
        rows[0]['length']=3
        self.assertIsNone(a.contrast(rows,['green','red'])['matched_length'])

    def test_genus_and_direction(self):
        x=np.array([[[5.,1],[1,5]],[[10.,0],[0,1]],[[2.,1],[1,2]]])
        g=['a','a','b']
        anonymous=x[2]
        diff=a.shifts(x,g,anonymous)['other_genera']
        np.testing.assert_array_equal(diff,[[1,-1],[1,-1],[7,-2.5]])
        self.assertEqual(a.prediction(x,g,anonymous)['copy']['hits'],0)
        with self.assertRaises(ValueError):
            a.shifts(x,['a']*3,anonymous)
        same=np.stack([anonymous]*3)
        rep=a.prediction(same,g,anonymous)
        self.assertEqual(rep['other_genera']['hits_by_direction'],[3,3])
        self.assertEqual(rep['generic']['both'],3)

    def test_layer_denominators(self):
        x=np.zeros((3,2,5))
        z=a.field_metric(x,['a','a','b'],x[0],[2,2,3])
        self.assertIsNone(z['within_length_fraction'])
        self.assertIsNone(z['heldout_relative_rmse']['other_genera'])
        x[0,0]=1
        x[1,0]=-1
        self.assertEqual(a.field_metric(x,['a','a','b'],x[0],[2,2,3])['within_length_fraction'],1)


if __name__=='__main__':
    unittest.main()

"""Isolated algebra checks. No observed data or input files."""
from fractions import Fraction as F
from itertools import product
import unittest
from p4449_local_limits import necessary,ruled_out


class Algebra(unittest.TestCase):
    def test_edge_and_scale(self):
        for u,b,e in product([F(1,8),F(4,9),F(3,4)], [7,16,32], [F(1,10),F(1,3)]):
            limits=necessary(u,b,e)
            it=limits['common_multiplier']
            self.assertTrue(ruled_out(u,it/2,it/2,leak=e))
            self.assertFalse(ruled_out(u,it,it,leak=e))
            self.assertEqual(limits['budget_if_leak_fixed'],b*it)
            self.assertEqual(limits['leak_if_budget_fixed'],e*it)
            self.assertTrue(ruled_out(u,target_correction=(1-u)/2,leak=e))
            self.assertFalse(ruled_out(u,target_correction=1-u,leak=e))

    def test_sharp_uniform_correction(self):
        count=0
        for j,k in product(range(1,17),range(1,11)):
            # 1-D continuous instance: target u, guard e, and coefficient budget 16.
            # Baseline w=1. At w=(1+e)/(u+e) opposite signed corrections suffice.
            u,e=F(j,17),F(k,11)
            w=(1+e)/(u+e)
            d=necessary(u,leak=e)['uniform_correction']
            self.assertLessEqual(w,16)
            self.assertEqual(w*u+d,1)
            self.assertEqual(w*e-d,e)
            self.assertFalse(ruled_out(u,target_correction=d,guard_correction=d,leak=e))
            self.assertTrue(ruled_out(u,target_correction=d*F(999,1000),guard_correction=d,leak=e))
            self.assertTrue(ruled_out(u,target_correction=d,guard_correction=d*F(999,1000),leak=e))
            count+=1
        print('Abstract 1-D exact equality and strict edge checks',count,flush=True)

    def test_zero_bound(self):
        self.assertIsNone(necessary(0)['budget_if_leak_fixed'])
        self.assertEqual(necessary(0)['uniform_correction'],1)
        self.assertTrue(ruled_out(0,10**8,10**8))
        self.assertFalse(ruled_out(0,target_correction=1))

    def test_bad_input(self):
        for u in (-1,1,2):
            with self.assertRaises(ValueError):
                necessary(u)
        with self.assertRaises(TypeError):
            necessary(0.2)
        with self.assertRaises(ValueError):
            ruled_out('1/2',guard_correction=-1)


if __name__=='__main__':
    import sys
    from pathlib import Path
    ROOT=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(ROOT))
    from deploy.storage_policy import check_write
    check_write(ROOT/'tests/gpt5/result/p4449/engineering',4*2**20)
    unittest.main()

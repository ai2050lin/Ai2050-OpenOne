"""Isolated engineering checks against hand-solvable matrices. No research data or API."""
from fractions import Fraction as F
from pathlib import Path
import sys, unittest
import numpy as np
from p4441_write_bounds import solve, verify, evaluate_fixed, best_coordinate, rank_floor
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import check_write

class BoundsTest(unittest.TestCase):
    def check(self,t,p,b,e,optimum):
        result, raw=solve(t,p,b,e)
        self.assertEqual(result,verify(t,p,**raw,budget=b,leak=e))
        self.assertLessEqual(result.lower, optimum)
        self.assertGreaterEqual(result.upper, optimum)
        self.assertLess(float(result.upper-result.lower),1e-7)
        gain,leak,_=evaluate_fixed(t,p,raw['v'],result.scale)
        self.assertEqual((gain,leak),(result.lower,result.guarded))
        self.assertLessEqual(leak,e)
        self.assertLessEqual(best_coordinate(t,p,b,e)[0],result.upper)
        return result

    def test_additive_rectangle_sharp(self):
        r=self.check([[1,0,1,0]],[[1,0,0,1],[0,1,1,0],[0,1,0,1]],4,F(1,10),F(3,10))
        self.assertEqual(r.decision(),'excluded')

    def test_irreducible_input(self):
        r=self.check([[1,0,1,0,1]],[[1,0,0,1,0],[0,1,1,0,0],[0,1,0,1,0]],1,F(0),F(1))
        self.assertEqual(r.decision(),'witness')

    def test_opposing_paraphrases(self):
        self.check([[1,0],[-1,0]],[[0,1]],5,F(1,2),F(0))

    def test_joint_use_of_coordinates(self):
        self.check([[1,0],[0,1]],[[1,-1]],2,0,F(1))
        self.assertEqual(best_coordinate([[1,0],[0,1]],[[1,-1]])[0],0)

    def test_guard_equal_to_target(self):
        self.check([[2,3]],[[2,3],[0,0]],10,F(1,8),F(1,8))

    def test_absolute_guard_and_negative_coefficient(self):
        self.check([[-2],[-4]],[[1],[-5]],3,F(1,2),F(1,5))
        self.assertEqual(best_coordinate([[-2],[-4]],[[1],[-5]],3,F(1,2)),(F(1,5),0,-F(1,10)))

    def test_repair_overbudget_and_dual_slack(self):
        r=verify([[2,1]],[[0,-8]],[3,1],[2],[0],1,F(1,4))
        self.assertEqual((r.scale,r.lower,r.upper),(F(1,32),F(7,32),F(2)))
        self.assertEqual(r.decision(),'unresolved')
        self.assertEqual(evaluate_fixed([[-1,0]],[[0,-8],[0,9]],[3,1],r.scale),(-F(3,32),F(9,32),1))

    def test_exact_under_cancellation(self):
        r=verify([[2**53,1,-2**53]],[[0,0,0]],[1,1,1],[1],[0],3,0)
        self.assertEqual(r.lower,1)

    def test_bad_data(self):
        for t,p,b,e in [([],[[0]],1,0),([[1]],[[2,3]],1,0),([[np.nan]],[[1]],1,0),
                        ([[0]],[[1]],-1,0),([[0]],[[1]],1,-1)]:
            with self.assertRaises(ValueError): solve(t,p,b,e)
        with self.assertRaises(ValueError):verify([[1]],[[2]],[3],[0],[0],1,0)
        with self.assertRaises(ValueError):verify([[1]],[[2]],[3],[-1],[0],1,0)

    def test_dimension(self):
        self.assertEqual([rank_floor(10**6,F(1,d)) for d in (1,10,20,100,1000)],[1,100,400,9901,500001])
        self.assertEqual(rank_floor(10**6,0),10**6)
        with self.assertRaises(ValueError): rank_floor(0,1)

    def test_transfer_uses_training_scale_only(self):
        from p4441_local import linear_case
        train=np.array([True,True,False,False])
        target=np.array([True,False,True,False])
        rows=np.array([[1,0],[0,1],[1,0],[0,1]],dtype=float)
        a,first=linear_case(rows,train,~train,target)
        rows[3,0]=2048
        b,second=linear_case(rows,train,~train,target)
        self.assertEqual(a['denominator'],1)
        self.assertEqual(a['denominator'],b['denominator'])
        self.assertEqual(a['gain'],b['gain'])
        self.assertTrue(np.array_equal(first['v'],second['v']))
        self.assertTrue(a['held']['passed'])
        self.assertFalse(b['held']['passed'])
        self.assertEqual(b['held']['worst'],3)

    def test_joint_witness_not_single_weight(self):
        from p4441_local import linear_case
        z=np.array([[1,0],[0,1],[1,-1],[1,0],[0,1],[1,-1]],dtype=float)
        train=np.array([True,True,True,False,False,False])
        target=np.array([True,True,False,True,True,False])
        report,_=linear_case(z,train,~train,target)
        self.assertTrue(report['held']['passed'])
        self.assertFalse(report['single']['held']['passed'])

    def test_exclusion_does_not_follow_from_an_infeasible_trial(self):
        r=verify([[1.,0.]],[[0.,1.]],[0.,1.],[1.],[0.],2,F(1,10))
        self.assertEqual(r.decision(),'unresolved')

    def test_tolerance_boundary_is_exact(self):
        r=verify([[10]],[[1]],[1],[10],[100],1,F(1,10))
        self.assertEqual((r.lower,r.upper),(1,1))
        self.assertEqual(r.decision(),'witness')
if __name__=='__main__':
    check_write(ROOT/'tests/gpt5/result/p4441/engineering',1<<20)
    unittest.main()

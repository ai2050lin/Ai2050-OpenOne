"""Pure engineering tests on constructed rational examples, no observations."""
from fractions import Fraction as F
from itertools import product
import unittest
import p4451_gate_change as gate


class Change(unittest.TestCase):
    def test_zero_is_ambiguous(self):
        row=gate.change([1],['-2/5'])
        self.assertEqual((row['fresh'],row['change'],row['guard']),(0,F(-2,5),False))
        self.assertTrue(gate.change([0],['-2/5'])['guard'])
        self.assertFalse(gate.change([-1],[1])['target'])
        self.assertTrue(gate.change([0],[1])['target'])
        self.assertTrue(gate.change(['1/10'],[-3])['guard'])
        self.assertFalse(gate.change(['101/1000'],[-3])['guard'])

    def test_active_branch_and_switch(self):
        # When the negative branch was far above the bottleneck it can be safe.
        self.assertTrue(gate.change([3,1],[-1,0])['guard'])
        self.assertFalse(gate.change([1,3],[-1,0])['guard'])
        self.assertEqual(gate.change([1,2],[2,-2])['change'],-1)
        self.assertFalse(gate.change([1,4],[2,-1])['guard'])

    def test_exact_grid_and_worst_case(self):
        points=[F(k,10) for k in (-12,-1,0,1,2,10,20)]
        count=0
        for n in (1,2):
            for shift in product(points,repeat=n):
                witness,q=gate.endpoint_witness(shift)
                self.assertEqual(abs(gate.change(witness,shift)['change']),q)
                self.assertEqual(q,max(map(abs,shift)))
                for start in product(points,repeat=n):
                    r=gate.change(start,shift)
                    self.assertLessEqual(abs(r['change']),q)
                    if n==1 and shift[0]<0:
                        self.assertEqual(r['change'],-min(-shift[0],max(start[0],0)))
                    count+=1
        print('Exact abstract base and shift cases',count,flush=True)
        self.assertEqual(count,2450)

    def test_one_sided_lower_bound_is_tight(self):
        # Guard x=-1, target x=10u. Two-sided limit 0.1 makes the optimum u.
        for k in range(1,10):
            u=F(k,10)
            v=F(1,10)/u
            self.assertEqual(gate.required_negative(u),v)
            self.assertEqual(10*u*v,1)
            self.assertEqual(gate.output([-v]),0)
        for u in (0,1,-1):
            with self.assertRaises(ValueError):
                gate.required_negative(u)
        with self.assertRaises(TypeError):
            gate.required_negative(.2)
        with self.assertRaises(ValueError):
            gate.change([0],[1,1])


if __name__=='__main__':
    import sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    from deploy.storage_policy import check_write
    check_write(root/'tests/gpt5/result/p4451/engineering',8*2**20)
    unittest.main()

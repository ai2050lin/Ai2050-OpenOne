"""Engineering fixtures only. Do not read any real activations."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1')
import unittest
from fractions import Fraction as F
from pathlib import Path
import sys
import numpy as np
import p4450_split as model
import p4441_write_bounds as baseline


class SplitTests(unittest.TestCase):
    def test_clip_alone(self):
        x,p=np.array([[1.]]),np.array([[-1.]])
        raw,_=baseline.solve(x,p)
        single,_=model.solve(x,[p])
        self.assertLess(raw.upper,1)
        self.assertEqual(single.lower,16)

    def test_and_is_useful(self):
        t=np.array([[.5,.5]])
        a,b=np.array([[1.,0.]]),np.array([[0.,1.]])
        single,_=model.solve(t,[np.vstack([a,b])])
        dual,proof=model.solve(t,[a,b])
        self.assertLess(single.upper,1)
        self.assertLessEqual(dual.lower,4)
        self.assertGreaterEqual(dual.upper,4)
        self.assertGreaterEqual(dual.lower,1)
        values=model.predict(np.vstack([t,a,b]),proof['v'],dual.scale)
        self.assertAlmostEqual(values[0],float(dual.lower))
        self.assertLessEqual(values[1:].max(),.1+1e-12)
        # Exact primal and dual. A solver may return an equally good point
        # with nonzero permitted leakage, and rounded coefficients.
        hand=model.verify(t,[a,b],[[0,8],[8,0]],[[.5],[.5]],[0,0])
        self.assertEqual((hand.lower,hand.upper),(4,4))

    def test_no_doubled_budget(self):
        t,a=np.array([[1/16]]),np.array([[0.]])
        single,_=model.solve(t,[a])
        dual,_=model.solve(t,[a,a])
        self.assertEqual(single.lower,1)
        self.assertEqual(dual.upper,F(1,2))
        self.assertEqual(dual.norm,16)

    def test_reject_bad_dual(self):
        t,p=np.eye(2),np.zeros((1,2))
        _,proof=model.solve(t,[p,p])
        for k in ('alpha','beta'):
            changed={**proof,k:-np.ones_like(proof[k])}
            with self.assertRaises(ValueError):
                model.verify(t,[p,p],**changed)
        with self.assertRaises(ValueError):
            model.solve(t,[])
        with self.assertRaises(ValueError):
            model.solve(t,[np.full((1,2),np.inf)])

    def test_swapping_groups(self):
        rng=np.random.default_rng(4450)
        for i in range(36):
            t=rng.integers(-8,9,(4,7))/8
            a,b=(rng.integers(-8,9,(n,7))/8 for n in (5,9))
            left,proof=model.solve(t,[a,b])
            right,_=model.solve(t,[b[::-1],a[::-1]])
            self.assertLessEqual(left.lower,right.upper)
            self.assertLessEqual(right.lower,left.upper)
            y=model.predict(np.vstack([t,a,b]),proof['v'],left.scale)
            self.assertLessEqual(y[4:].max(),.1+1e-10)
            self.assertAlmostEqual(y[:4].min(),float(left.lower),places=8)

    def test_layout_and_counterexample(self):
        code=np.repeat([0,1,2,4,8],[4,4,4,228,8])
        x=np.zeros((248,2))
        x[:4]=[.5,.5]
        x[4:12]=[1,0]
        x[12:]=[0,1]
        result=model.candidate(x,code)
        self.assertLess(result['single_clip'][0].upper,1)
        self.assertGreater(result['split_clip'][0].lower,1)
        # Both guards are now in the first group. The two-unit function still
        # works, while this forced assignment cannot certify it.
        x[[4,12]]=x[[12,4]]
        self.assertLess(model.candidate(x,code)['split_clip'][0].upper,1)
        proof=result['split_clip'][1]
        self.assertLessEqual(model.predict(x,proof['v'],result['split_clip'][0].scale)[4:].max(),.1)
        with self.assertRaises(ValueError):
            model.candidate(x,code[::-1][:-1])


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    from deploy.storage_policy import check_write
    check_write(root/'tests/gpt5/result/p4450/engineering',8*2**20)
    unittest.main()

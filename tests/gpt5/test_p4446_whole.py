"""Isolated exact checks for the whole-object guard certificate."""
import sys
from pathlib import Path
from dataclasses import replace
from fractions import Fraction as F
import itertools
import unittest
import numpy as np
import p4446_whole as w
from p4441_write_bounds import solve

def brute(t,p,z,b,e):
    # Independent oracle: maximum of concave min of finitely many lines
    # is attained at an endpoint or intersection of two lines.
    lines=[(1+e+s*b*(a-c),-2*e-s*b*(u-c))
           for a,c,u in zip(t,p,z,strict=True) for s in (-1,1)]
    candidates=[F(0),F(1)]+[F(d-b0,a-c) for (a,b0),(c,d) in itertools.combinations(lines,2) if a!=c]
    return max(min(a*l+c for a,c in lines) for l in candidates if 0<=l<=1)>0

class Test(unittest.TestCase):
    def test_skin_flesh_balanced(self):
        for a,b in [(0,1),(1,0)]:
            proof=w.exclude([a,b],[b,a],[.5,.5])
            self.assertTrue(w.verify([a,b],[b,a],[.5,.5],proof))
            self.assertFalse(w.verify([a,b],[b,a],[.5,.5],replace(proof,limit=F(0))))
            r,_=solve([[a,b]],[[b,a],[.5,.5]],16,F(1,10))
            self.assertLessEqual(r.lower,F(3,10))
            self.assertGreaterEqual(r.upper,F(3,10))
            self.assertLess(float(r.upper-r.lower),1e-8)

    def test_sharp_leak(self):
        for e in (F(1,3),F(1,3)+F(1,10**20)):
            self.assertIsNone(w.exclude([1,0],[0,1],[.5,.5],16,e))
        self.assertIsNotNone(w.exclude([1,0],[0,1],[.5,.5],16,F(1,3)-F(1,10**20)))

    def test_full_mixture(self):
        for i in range(101):
            t,p=[1,0],[0,1]
            v=[F(i,100),1-F(i,100)]
            for a,c,k in [(t,p,v[0]),(p,t,v[1])]:
                out=w.exclude(a,c,v)
                self.assertEqual(out is not None,k>F(2,11))
                if out:self.assertTrue(w.verify(a,c,v,out))

    def test_equality_on_residual(self):
        # Both directions work at exactly 7/320 via columns (16,0),(0,16).
        t,p,z=[F(1,16),-F(1,160)],[-F(1,160),F(1,16)],[F(1,160)]*2
        self.assertEqual((t[0]+p[0])/2-z[0],F(7,320))
        for a,c in [(t,p),(p,t)]:
            self.assertIsNone(w.exclude(a,c,z))
            d=[v+F(1,10**30) for v in z]
            self.assertIsNotNone(w.exclude(a,c,d))

    def test_one_conflict_can_be_missed(self):
        # Target is zero; no possible gain. This simple certificate need not find it.
        self.assertIsNone(w.exclude([0],[0],[1]))
        r,_=solve([[0]],[[0],[1]],16,F(1,10))
        self.assertEqual(r.decision(),'excluded')

    def test_zero_slope_and_crossing(self):
        for e in (F(0),F(1,10)):
            for z in (F(0),-2*e,-2*e-1):
                t,p=[-1-e],[0]
                self.assertEqual(w.exclude(t,p,[z],1,e) is not None,brute(t,p,[z],1,e))

    def test_exhaustive_against_intersections(self):
        checked=certified=0
        for k in itertools.product((-1,0,1),repeat=6):
            t,p,v=k[:2],k[2:4],k[4:]
            for e in (F(0),F(1,10),F(1,3)):
                b=F(16)
                out=w.exclude(t,p,v,b,e)
                self.assertEqual(out is not None,brute(t,p,v,b,e))
                if out:
                    self.assertTrue(w.verify(t,p,v,out,b,e))
                    certified+=1
                checked+=1
        print('triples by tolerance',checked,'exclusion certificates',certified,flush=True)

    def test_against_unrestricted_solver(self):
        rng=np.random.default_rng(4446)
        for i in range(40):
            a,c=rng.integers(-3,4,(2,4))
            z=a*.75+c*.25+rng.integers(-1,2,4)/128
            a,c=map(lambda x:list(map(float,x)),(a,c))
            z=list(map(float,z))
            proof=w.exclude(a,c,z)
            self.assertIsNotNone(proof)
            cert,_=solve([a],[c,z],16,F(1,10))
            self.assertTrue(cert.lower<=proof.limit<1 and cert.upper<1)
        print('independent LP checks',40,flush=True)

    def test_reject(self):
        for args in [([],[],[]),([1],[1],[2,1]),([1],[1],[1],0),([1],[1],[1],1,1)]:
            with self.assertRaises(ValueError):w.exclude(*args)

    def test_large_integer_inputs(self):
        x=np.array([2**62,1],dtype=np.int64)
        y=np.array([-2**62,-1],dtype=np.int64)
        z=np.zeros(2,dtype=np.float32)
        proof=w.exclude(x,y,z)
        self.assertTrue(w.verify(x,y,z,proof))
        self.assertEqual(proof,w.exclude(x.tolist(),y.tolist(),[0,0]))

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from deploy.storage_policy import check_write
    check_write(Path(__file__).parent/'result/p4446/engineering',4*2**20)
    unittest.main()

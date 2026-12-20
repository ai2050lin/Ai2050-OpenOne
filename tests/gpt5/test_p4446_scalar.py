"""Isolated CPU fixtures. No trained weights, questions, network or project observations."""
from fractions import Fraction as F
from itertools import product
import unittest
from pathlib import Path
import sys
import numpy as np
import p4446_scalar as s

def bits(z):
    x=np.asarray(z,dtype=np.float32)
    raw=x.view(np.uint32)
    if not (raw & 65535 == 0).all():
        raise ValueError('fixture must be BF16-exact')
    return (raw>>16).astype(np.uint16)

def oracle(g,x,y,q):
    # Direct enumeration of every family, sign, row, unit and column.
    g,x=s.decode(g),s.decode(x)
    choices={k:[] for k in sorted(set(y)) if k>=0}
    for i,j in product(range(g.shape[1]),range(x.shape[1])):
        v=[F(float(a))*F(float(b)) for a,b in zip(g[:,i],x[:,j])]
        found=[]
        for fam in choices:
            for sign in (-1,1):
                m=min(sign*a for k,a in zip(y,v) if k==fam)
                h=max(abs(a) for k,a in zip(y,v) if k!=fam)
                if m>0 and h<=q*m:
                    p=s.Pick(int(fam),i,j,sign,float(m),float(h))
                    choices[fam].append(p)
                    found.append(p)
        if len(found)>1:
            raise AssertionError('two owners')
    return ({k:len(v) for k,v in choices.items()},
            {k:min(v,key=lambda p:p.key) for k,v in choices.items() if v})

def rectangle():
    # A skin, A flesh, B skin, B flesh. Each x is identity plus part.
    # g=B(SiLU(8*x[:2])). Fixed real outer products of these BF16 inputs.
    return (bits([[8,0],[8,0],[0,8],[0,8]]),
            bits([[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1]]),[0,1,2,3])

class Scalar(unittest.TestCase):
    def same(self,g,x,y,q=F(1,10),tile=(2,3)):
        a,b,why=s.scan(g,x,y,q,tile=tile)
        self.assertEqual((a,b),oracle(g,x,y,q))
        self.assertEqual(sum(a.values()),why['pass_count'])
        for p in b.values():
            self.assertTrue(s.audit(g,x,y,p,q)['passed'])
        return a,b,why

    def test_additive_cues_product(self):
        g,x,y=rectangle()
        self.assertEqual(self.same(g,x,y,0)[0],{0:1,1:1,2:1,3:1})
        self.assertEqual(self.same(g,bits(np.ones((4,1))),y)[1],{})
        self.assertEqual(self.same(bits(np.ones((4,1))),x,y)[1],{})
        p=self.same(g,x,y)[1][1]
        self.assertEqual((p.unit,p.coordinate,p.unit_dose),(0,3,F(1,8)))

    def test_whole_guard(self):
        g,x,y=rectangle()
        # Extra unqualified A has equal loading on both part coordinates.
        a,b,_=self.same(np.vstack([g,g[0]]),np.vstack([x,bits([[1,0,.5,.5]])]),y+[-1])
        self.assertEqual(a,{0:0,1:0,2:1,3:1})
        self.assertEqual(set(b),{2,3})

    def test_both_signs_and_zero(self):
        a,b,c=self.same(bits([[1],[1],[1]]),bits([[-2,0,2,0],[-1,0,-2,0],[0,1,0,0]]),[0,0,1])
        self.assertEqual((a,b[0].sign,b[1].sign),({0:1,1:1},-1,1))
        self.assertEqual((c['zero'],c['sign_or_missing']),(1,1))

    def test_exact_boundary(self):
        a,b,c=self.same(bits([[5],[1],[4]]),bits([[2,2],[1,1.0078125],[3,3]]),[0,1,0])
        self.assertEqual((a,b[0].ratio,b[0].minimum,b[0].spill),({0:1,1:0},F(1,10),10.,1.))

    def test_one_family_repeated_rows(self):
        a,b,_=self.same(bits([[1],[1],[1],[1]]),bits([[2],[2],[1],[0]]),[7,7,7,-1])
        self.assertEqual((a,b[7].minimum,b[7].spill),({7:1},1.,0.))

    def test_same_peak_and_guard_only(self):
        a,b,c=self.same(bits([[1],[1],[1]]),bits([[4,5,4],[-4,5,2],[0,-1,5]]),[0,1,-1])
        self.assertFalse(b)
        self.assertEqual((c['guard'],c['excess_spill']),(1,2))

    def test_holdout_cannot_change_dose(self):
        g=bits([[8],[0]])
        x=bits([[1],[1]])
        p=self.same(g,x,[0,1])[1][0]
        self.assertFalse(s.audit(g,bits([[.5],[1]]),[0,1],p)['passed'])
        self.assertFalse(s.audit(g,bits([[-1],[1]]),[0,1],p)['passed'])
        self.assertFalse(s.audit(bits([[16],[1]]),x,[0,1],p)['passed'])
        self.assertTrue(s.audit(bits([[16],[0]]),x,[0,1],p)['passed'])
        with self.assertRaises(ValueError):s.audit(g,x,[1,2],p)

    def test_extreme_bf16(self):
        # Include smallest subnormal and largest finite value of both signs.
        z=np.array([[1,0x7f7f,0x8001],[0,0,0],[2,0x7f7f,0xff7f]],np.uint16)
        self.same(z,z,[4,5,4],tile=(1,1))
        self.same(z,z,[4,5,6],tile=(2,2))

    def test_nonfinite_and_bad_inputs(self):
        g,x,y=rectangle()
        for t in (-1,1,.1,F(1,2**32)):
            with self.assertRaises(ValueError):s.scan(g,x,y,t)
        for bad in ([1,2],[-1]*4,[2]*4,[1,-2,-1,3],[1.,2.,3.,4.]):
            with self.assertRaises(ValueError):s.scan(g,x,bad)
        for bad in (x.astype(np.float32),x.ravel(),x[:,:0],x[:3]):
            with self.assertRaises(ValueError):s.scan(g,bad,y)
        for code in [0x7fc0,0xff80]:
            x[2,1]=code
            with self.assertRaises(ValueError):s.scan(g,x,y)

    def test_exhaustive_scalar(self):
        # All signed products [-1,0,1]^8 for a 4-query panel.
        for z in product((-1,0,1),repeat=8):
            g,x=np.array(z).reshape(2,4,1)
            self.same(bits(g),bits(x),[0,1,0,-1])
        print('exhaustive panels',3**8,flush=True)

    def test_tiling_determinism(self):
        rng=np.random.default_rng(4446)
        for j in range(96):
            y=np.array([3,0,3,2,0,-1,5,2,8])
            rng.shuffle(y)
            g,x=[bits(rng.integers(-7,8,(len(y),n))) for n in [4,7]]
            q=(0,F(1,10),F(2,3),F(9,10))[j%4]
            result=self.same(g,x,y,q)
            self.assertEqual(result,s.scan(g,x,y,q,tile=(4,7)))
            self.assertEqual(result,s.scan(g[::-1],x[::-1],y[::-1].copy(),q,tile=(1,1)))
        print('multi-column panels',96,'candidate positions',96*4*7,flush=True)

    def test_optimal_lexical_tie(self):
        g=bits([[1,1],[1,1]])
        x=bits([[10,20,20,10],[1,1,1,0.5]])
        p=self.same(g,x,[0,1],tile=(1,1))[1][0]
        self.assertEqual((p.ratio,p.minimum,p.unit,p.coordinate),(F(1,20),20.,0,1))

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from deploy.storage_policy import check_write
    check_write(Path(__file__).parent/'result/p4446/engineering',4*2**20)
    unittest.main()

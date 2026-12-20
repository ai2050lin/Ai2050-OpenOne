"""Construction-only checks for P4455 attribution. No real inputs."""
import unittest
import p4455_source as s
from p4455_source import np

class Source(unittest.TestCase):
    def test_ledger(self):
        rng=np.random.default_rng(777)
        x=rng.normal(size=(6,80))
        w=rng.normal(size=80)
        g=rng.normal(size=80)
        z=x*g/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-6)
        u=z@w
        self.assertLess(s.ledger(z,x,u,w,g)[1]['max_dot_error'],1e-12)
        with self.assertRaises(ValueError):s.ledger(z,x,u+1,w,g)

    def test_additivity(self):
        x=np.arange(20*4*2*12).reshape(20,4,2,12)
        self.assertFalse(s.contrasts(x).any())
        x[2,1,1,3]+=7
        y=x.sum(-1)
        a=s.share(s.contrasts(x),s.contrasts(y))
        self.assertAlmostEqual(a[3],1.)

    def test_genus(self):
        rng=np.random.default_rng(55)
        ids=np.arange(160).reshape(20,4,2)
        rows=[dict(genus=i//16,spans={'N':[1]}) for i in range(160)]
        x=rng.normal(size=(160,5120))
        w=np.zeros(5120)
        w[281]=3
        y=x@w
        a,p=s.fold(rows,ids,x*w,y,w)
        self.assertLess(a['scores']['cov1']['rmse'],1e-10)
        y[:16]+=1000
        y[100]+=30
        _,p2=s.fold(rows,ids,x*w,y,w)
        y[100]-=30
        _,p3=s.fold(rows,ids,x*w,y,w)
        for k in p:self.assertTrue(np.allclose(p[k][:2],p3[k][:2]))
        self.assertFalse(np.array_equal(p['role'][:2],p2['role'][:2]))

if __name__=='__main__':unittest.main()

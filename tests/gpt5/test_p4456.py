"""Model-free P4456 contract tests."""
import unittest,json
import p4456_basis as b
import p4456_metrics as m
from p4456_basis import np
class Test(unittest.TestCase):
    def test_set(self):
        rng=np.random.default_rng(21)
        z=rng.normal(size=(32,17408))
        y=z[:,112]+z[:,1300]
        sel,_,_=b.select(z,y,rng.normal(size=17408),np.ones(17408))
        idx=sel['indices']
        self.assertEqual(len(set(idx['joint']+idx['match0']+idx['match1'])),512)
        self.assertEqual(set(idx['positive']),set(idx['odd']+idx['even']))
        json.dumps(sel)
    def test_dose(self):
        rng=np.random.default_rng(13)
        z=b.cap.to_bits(rng.normal(size=(16,12)))
        w=rng.normal(size=(12,22)).astype('float32')
        v,d=b.scaled(z,w,dict(positive=[0,1,2],match0=[3,4,5],match1=[6,7,8]))
        for k in v:self.assertTrue(np.allclose(d[k],d['positive'],rtol=.02))
    def test_match(self):
        rows=[dict(noun=str(i//8),form=i%8//4,role=i%2,order=i%4//2,phrase=str(i%2)) for i in range(32)]
        trial=np.repeat([0.,.1,1.,1.6],8)
        selected=m.matched(rows,np.ones(32),trial,1)
        self.assertEqual(selected,[(i,i+8) for i in range(8)])
        self.assertFalse(m.paired_metrics(rows,selected,trial,trial)['passed'])
    def test_cells(self):
        u=np.random.default_rng(100).normal(size=128)
        self.assertAlmostEqual(b.paired_share(u,.6*u,1),.4)
        self.assertAlmostEqual(b.paired_share(u,u+np.arange(128)%2,0),0)
if __name__=='__main__':unittest.main()

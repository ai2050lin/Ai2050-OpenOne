import unittest
import copy
import numpy as np
import p4461_run as c
import p4461_score as s
import p4461_natural as n
import p4461_matched as j
import p4461_heads as h

class Boundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=c.a.rows()[:1600]
        cls.maps=c.maps(cls.rows)

    def test_mapping(self):
        p,k=[np.array(self.maps[x]) for x in ['P','N']]
        self.assertTrue(np.array_equal(k[p],p[k]))
        for vec in (p,k):
            self.assertTrue(np.array_equal(vec[vec],np.arange(1600)))
        self.assertEqual(int((k==np.arange(1600)).sum()),80)
        self.assertEqual(len(np.unique(np.array(self.maps['pairs']))),76)

    def test_no_label(self):
        rows=copy.deepcopy(self.rows)
        rows[1]['ids'][-1]+=1
        with self.assertRaisesRegex(ValueError,'input control'):c.maps(rows)

    def test_nonadditive(self):
        x=np.arange(80)[:,None,None]+np.arange(2)[None,:,None]+np.array([0,3])[None,None,:]
        pairs=np.array(self.maps['pairs'])
        for k in 'PN':
            flipped=np.flip(x,2) if k=='P' else x.copy()
            if k=='N':
                for i,j in pairs:flipped[[i,j]]=x[[j,i]]
            self.assertEqual(float(abs(s.contrast((flipped-x).ravel(),pairs,k)).max()),0.)
        x=x*np.arange(1,81)[:,None,None]
        d=x[:,:,::-1]-x
        self.assertGreater(abs(s.contrast(d,pairs,'P')).max(),0.)

    def test_direction(self):
        rng=np.random.default_rng(17)
        d=rng.normal(size=(40,2,2))
        counts=np.ones((10,40))
        for alpha in [0,1,.3,-1]:
            v=s.estimate(d,alpha*d,counts)
            self.assertAlmostEqual(v['error'],abs(1-alpha))
            self.assertAlmostEqual(v['prefix_error'],abs(alpha))
            self.assertAlmostEqual(v['share'],alpha)

    def test_zero(self):
        with self.assertRaisesRegex(ValueError,'no natural effect'):
            s.estimate(np.zeros((20,4)),np.ones((20,4)),np.ones((3,20)))

    def test_no_evaluation_in_fit(self):
        rng=np.random.default_rng(10)
        x=rng.normal(size=(1800,30))
        y=rng.normal(size=(1800,2))
        pred=n.ridge(x,y)
        y[:1600]*=100
        self.assertTrue(np.array_equal(pred,n.ridge(x,y)))
        x[:1600:2]*=100
        self.assertTrue(np.array_equal(pred[1:1600:2],n.ridge(x,y)[1:1600:2]))

    def test_common_part_does_not_count(self):
        rows=np.arange(80)[:,None,None]+np.array([[1,3],[4,9]])[None]
        self.assertTrue((n.centered(rows.ravel())==0).all())
        rows[0,0,1]+=3
        self.assertGreater(abs(n.centered(rows.ravel())).max(),2)

    def test_shrinkage(self):
        rng=np.random.default_rng(14)
        x=rng.normal(size=(1792,6))
        y=rng.normal(size=(1792,2))
        d=x-x[n.TRAIN].mean(0)
        a=d[n.TRAIN]
        mean=y[n.TRAIN].mean(0)
        l=.01*(a*a).sum()/len(a)
        pred=mean+d@np.linalg.solve(a.T@a+l*np.eye(6),a.T@(y[n.TRAIN]-mean))
        self.assertTrue(np.allclose(pred,n.ridge(x,y)))

    def test_head_masks(self):
        sel=h.split(self.maps)
        self.assertEqual(len(sel['test']),640)
        self.assertFalse({self.rows[i]['noun'] for i in sel['train']}&{self.rows[j]['noun'] for j in sel['test']})
        order=dict(ranks={'P':list(range(400)),'N':list(range(399,-1,-1))})
        for k in 'PN':
            mask={v:{(l,i) for l in h.LAYERS for i in h.heads(order,k+v,l)} for v in ['one','top','rest','all','other']}
            self.assertTrue(mask['one']<mask['top'])
            self.assertEqual(len(mask['top']),8)
            self.assertEqual(mask['top']|mask['rest'],mask['all'])
            self.assertFalse(mask['top']&(mask['rest']|mask['other']))

    def test_matched_reversal(self):
        x=np.arange(120.).reshape(30,2,2)**2
        effect=j.double(x)
        for axis in [1,2]:
            self.assertTrue(np.array_equal(j.double(np.flip(x,axis)),-effect))
        result=j.contrast(effect,-effect,effect,np.ones((2,30)))
        self.assertEqual((result['P'],result['N'],result['gap']),(0.,1.,1.))

if __name__=='__main__':unittest.main()

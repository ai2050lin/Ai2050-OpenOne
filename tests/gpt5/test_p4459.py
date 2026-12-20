import unittest
import numpy as np
import p4459_cube as c
import p4459_score as s
import p4459_predict as a

class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan,cls.q,cls.sel=c.design()
    def test_complement(self):
        for k in c.GROUPS:
            low,ix=c.mask(k+'_in',self.sel)
            high,iy=c.mask(k+'_out',self.sel)
            self.assertEqual((low,high),(0,1))
            self.assertEqual(sorted(ix+iy),list(range(17408)))
    def test_cube(self):
        for k in c.BITS:
            b,j=c.mask(k,self.sel)
            self.assertEqual(b,int(k[0]))
            self.assertEqual(9998 in j,k[2]=='1')
            self.assertEqual(12 in j,k[1]=='1')
    def test_cells(self):
        self.assertEqual(sorted(np.concatenate(list(c.FRAME.values()))),list(range(1600)))
        for ix in c.FRAME.values():
            self.assertTrue(np.array_equal(ix[::2]^1,ix[1::2]))
            self.assertTrue(np.array_equal((ix[::2]//2)%2,np.arange(160)%2))
    def test_interaction(self):
        vals={k:np.array([float(k=='111'),float(k[0]=='1')]) for k in c.BITS}
        r=s.shap(vals)
        for k in r:self.assertTrue(np.allclose(r[k],[1/3,int(k=='R')]))
    def test_target(self):
        v=np.repeat(np.arange(1600)//8,1)
        ab=c.a.frozen.read_pairs()
        self.assertTrue(np.array_equal(a.differential(v,c.FRAME['old0'])[:,0],
                                               ab[:,0]//2-ab[:,1]//2))
    def test_protection(self):
        v=np.ones(1600)
        self.assertEqual(s.guarded(v,c.FRAME['old0'],c.a.frozen.read_pairs()),(0,1))
    def test_cluster(self):
        x=np.ones(6)
        r=s.project(x,dict(R=x,O=x*0,Z=x*0),list('aabbbc'),np.random.default_rng(3))
        self.assertEqual((r['names'],r['R'],r['O'],r['Z']),(3,1,0,0))
    def test_all_new_masks(self):
        import p4459_compare as g
        sel=g.design()[2]
        self.assertEqual(set(sel['shared']),set(sel['withZ'])&set(sel['sizeZ']))
        for name in g.NEW:
            self.assertEqual(sorted(c.mask(name+'_in',sel)[1]+c.mask(name+'_out',sel)[1]),list(range(17408)))
    def test_single_colour(self):
        import p4459_hue as h
        x=h.center(np.array([1.,2.,-4.,5.]))
        u=h.single(x,2)
        self.assertAlmostEqual(u.sum(),0.)
        self.assertAlmostEqual(u[2],x[2])
        self.assertAlmostEqual((x-u)@u,0.)
    def test_shared_mask_is_not_an_edit(self):
        pairs=c.a.frozen.read_pairs()
        y=np.ones(1600)
        j=pairs[0,0]
        y[c.FRAME['old1'][j//2*4+j%2+np.array([0,2])]]=100.
        self.assertEqual(s.guarded(y,c.FRAME['old1'],pairs)[0],0)

if __name__=='__main__':unittest.main()

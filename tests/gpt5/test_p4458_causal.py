"""Check calibrated interventions, signs, bootstraps and reference pair orientation."""
import unittest
import p4458_exchange as e
import p4458_exchange_score as s
import p4458_factor as f
from p4458_run import np,cap

class Tests(unittest.TestCase):
    def test_donor(self):
        gap=s.strength(np.array([[4.,1.],[1.,6.],[5.,0.],[0.,3.]]),np.array([0,0]),np.array([1,1]))
        np.testing.assert_array_equal(gap,np.array([8.,8.]))
        self.assertEqual(s.share(gap,-gap),2.)
        self.assertEqual(s.share(gap,gap),0.)
        self.assertIsNone(s.share(np.zeros(3),np.zeros(3)))
        np.testing.assert_allclose(s.interval(gap,-gap,np.array([True,True]),np.ones((10,1))),[2.,2.])
    def test_controls(self):
        rng=np.random.default_rng(19)
        bits=cap.to_bits(rng.normal(size=(64,48)))
        sel={k:np.arange(i*16,i*16+16).tolist() for i,k in enumerate(['top16','ctrl0','ctrl1'])}
        c={k:rng.normal(size=(16,128)) for k in sel}
        a=e.calibrated(bits,c,sel)
        for tag in ['ctrl0','ctrl1']:self.assertLess(np.max(abs(a[tag+'_ratio']-1)),.02)
        with self.assertRaises(ValueError):e.calibrated(np.zeros_like(bits),c,sel)
    def test_groups(self):
        s=e.choose()
        self.assertEqual(s['one']+s['other15'],s['top16'])
        self.assertEqual(len(set(s['top16']+s['ctrl0']+s['ctrl1'])),48)
        self.assertEqual(len(set(np.concatenate(f.groups(False)))),144)
        self.assertTrue(set(np.concatenate(f.groups(False))).isdisjoint(e.INDICES['B']))
    def test_order(self):
        _,q=e.design()
        self.assertEqual(len(q['cases']),1600)
        for x,y in zip(q['cases'][::2],q['cases'][1::2]):
            self.assertEqual((x['noun'],x['pos'],x['order']),(y['noun'],y['pos'],y['order']))
            self.assertEqual((x['role'],y['role']),(0,1))
            self.assertNotEqual(x['ids'],y['ids'])

if __name__=='__main__':unittest.main()

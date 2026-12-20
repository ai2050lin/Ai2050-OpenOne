import unittest
import p4458_route as t
import numpy as np

class Mediation(unittest.TestCase):
    def test_full(self):
        a=np.array([1.,-1.,3.])
        v={'00':a,'11':2*a,'10':a,'01':2*a}
        s=t.estimate(v,['a','a','b'],np.random.default_rng(0))
        self.assertEqual((s['z'],s['only'],s['rescue'],s['names']),(1,0,0,2))
    def test_bypass(self):
        a=np.array([1.,-1.,3.])
        s=t.estimate({'00':a,'11':2*a,'10':2*a,'01':a},['x','x','y'],np.random.default_rng(0))
        self.assertEqual((s['z'],s['only'],s['rescue']),(0,1,1))
    def test_order(self):
        a=np.arange(40).reshape(8,5)
        b=a.reshape(4,2,-1)[:,::-1].reshape(8,-1)
        self.assertTrue(np.array_equal(b,a[np.arange(8)^1]))

if __name__=='__main__':unittest.main()

"""CPU-only design checks."""
import unittest
from p4457_score import np,ARMS,CUBES,allocate,inv,LABELS,describe

class Test(unittest.TestCase):
    def test_closed(self):
        self.assertEqual(set(ARMS),{inv(k) for k in ARMS})
        self.assertEqual(len(set(ARMS)),12)
        self.assertEqual(set(ARMS),{'0000','1111'}|set(LABELS.values())|{inv(k) for k in LABELS.values()})
    def test_additive(self):
        m={k:np.array(list(map(int,k)),float) for k in ARMS}
        for cube in CUBES:
            for key,v in allocate(m,cube).items():np.testing.assert_allclose(v,m[LABELS[key]])
    def test_product(self):
        m={k:np.tile(float(k[2:4]=='11'),32) for k in ARMS}
        boot=np.ones((8,4))
        s=describe(m,np.ones(32,bool),boot)
        self.assertTrue(s['paths']['Z']['passed'])
        self.assertFalse(s['paths']['G']['passed'])
        self.assertAlmostEqual(s['paths']['U']['share'],.5)
        self.assertAlmostEqual(s['paths']['G']['share'],.5)
        self.assertAlmostEqual(s['nonadditive']['CUG'],1)
    def test_no_effect(self):
        m={k:np.zeros(8) for k in ARMS}
        with self.assertRaises(ValueError):describe(m,np.ones(8,bool),np.ones((2,1)))

if __name__=='__main__':unittest.main()

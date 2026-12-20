"""Isolated tests of common-scale and exact contrast bookkeeping."""
import numpy as np
import unittest
from fractions import Fraction as F
from p4453_ledger import compare,ledger


class Ledger(unittest.TestCase):
    def test_common_scale(self):
        h=np.zeros((41,4,2))
        h[31:]=np.array([[1,0],[-1,0],[-1,0],[1,0]])
        g=np.ones(2)
        w=np.eye(2)
        y=h[-1]/np.sqrt(.5+1e-6)
        result,path=ledger(h,g,w,y,1e-6)
        self.assertEqual(result['variable_scale_term'],0)
        self.assertAlmostEqual(result['numerical_remainder'],0)
        self.assertEqual(np.flatnonzero(path.sum(1)).tolist(),[31])

    def test_scaling_not_interaction(self):
        h=np.zeros((41,4,2))
        h[-1]=np.array([[2,1],[1,1],[2,3],[1,3]])
        y=h[-1]/np.sqrt(np.mean(h[-1]**2,axis=1,keepdims=True)+1e-6)
        result,path=ledger(h,np.ones(2),np.eye(2),y,1e-6)
        self.assertEqual(result['constant_scale_term'],0)
        self.assertNotEqual(result['variable_scale_term'],0)
        self.assertAlmostEqual(result['observed'],result['variable_scale_term'])

    def test_raw_floor(self):
        rows={k:k for k in range(4)}
        pairs=[dict(item=2,rows=[0,1],length=2),dict(item=3,rows=[2,3],length=2)]
        y=np.array([[4,2],[2,4],[1,5],[5,1]])
        result=compare(rows,y,[1,2],pairs,True)
        self.assertEqual(F(result['floor']),F(3,2))
        self.assertIsNone(compare(rows,y,[1,2],pairs[:1],True))


if __name__=='__main__':unittest.main()

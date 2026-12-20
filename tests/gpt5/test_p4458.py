"""Model-free tests for coverage and leakage."""
import unittest
import p4458_run as x
import p4458_metrics as m
from p4458_run import np

class Test(unittest.TestCase):
    def test_coverage(self):
        rows=x.rows()
        self.assertEqual(len(rows),2336)
        for k,ix in x.INDICES.items():
            self.assertEqual(len(set(ix)),320)
            self.assertEqual(len(m.expanded(k)),544)
            self.assertTrue(set(ix).isdisjoint(m.expanded(k)))
            self.assertEqual(len(set(m.expanded(k))),544)
            self.assertEqual(set(x.T[m.expanded(k)]),{-1})
    def test_first(self):
        self.assertEqual(m.first3([1,1,0,1,1,1,1]),3)
        self.assertIsNone(m.first3([0,1,1]))
    def test_tie(self):
        pred=np.zeros((2,160))
        pred[0,2]=1
        pred[1,:2]=1
        got=m.aggregate(pred,np.array([2,1]))
        self.assertEqual(got['joint'].tolist(),[True,False])
        self.assertEqual(got['name'].tolist(),[True,True])
        self.assertEqual(got['role'].tolist(),[True,False])
    def test_worst_guard(self):
        pred=(x.T[:,None]==np.arange(160)).astype(float)
        scores=np.stack([pred,pred])
        pairs=np.array([[1,3],[1,5],[3,5]])
        scores[0,1601,1]=-.4
        scores[1,2080,3]=.19
        counts=m.amps(scores**2,'A',pairs)[0]
        self.assertEqual(counts['within'],3)
        self.assertEqual(counts['extra'],1)

if __name__=='__main__':unittest.main()

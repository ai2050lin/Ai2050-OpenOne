"""Guard calculations and pair scoring under controlled inputs, no model inference."""
import unittest
from p4457_address import np,solve,assess,best_unit

class Test(unittest.TestCase):
    def test_train_generalization(self):
        t=np.tile([0,1],4)
        forms=np.repeat([0,1],4)
        base=np.ones(8)
        v=np.eye(2)[t]
        ix=np.flatnonzero(forms==0)
        K=v@v.T
        p=solve(K,ix,v[ix],1.e-6)
        self.assertTrue(assess(p,t,forms,0,base,1)['passed'].all())
        p[7,0]=.2
        self.assertEqual(assess(p,t,forms,0,base,1)['passed'].tolist(),[False,True])
        p[7,0]=-.2
        self.assertEqual(assess(p,t,forms,0,base,1)['passed'].tolist(),[False,True])

    def test_unit(self):
        t=np.tile([0,1],4)
        v=np.eye(2)[t]
        X=np.column_stack((np.ones(8),v[:,0],-v[:,1]))
        ans,units=best_unit(X,np.arange(4),v[:4])
        self.assertEqual(units,[1,2])
        np.testing.assert_allclose(ans,v)

    def test_zero_cannot_select(self):
        t=np.tile([0,1],4)
        a=assess(np.zeros((8,2)),t,np.repeat([0,1],4),1,np.ones(8),1)
        self.assertFalse(a['passed'].any())

if __name__=='__main__':unittest.main()

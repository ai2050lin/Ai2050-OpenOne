"""Check ties and the limit of editing the white logits alone."""
import unittest
from p4456_offset import np,winner


class Tests(unittest.TestCase):
    def test_ties(self):
        values=np.array([[1,2,3],[4,3,4],[2,3,3],[-3,-2,-4]],float)
        self.assertEqual(winner(values).tolist(),[2,-1,-1,1])

    def test_white_only(self):
        rng=np.random.default_rng(4456)
        original=rng.integers(-3,4,(100,11)).astype(float)
        fixed=original.copy()
        fixed[:,9]=-np.inf
        for offset in np.arange(-9,10,.5):
            x=original.copy()
            x[:,9]+=offset
            ans=winner(x)
            eligible=(ans>=0)&(ans!=9)
            self.assertTrue(np.all(winner(fixed)[eligible]==ans[eligible]))


if __name__=='__main__':unittest.main()

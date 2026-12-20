"""Check paired material and scope, without model inference."""
import unittest
import p4457_ending as e

class Test(unittest.TestCase):
    def test_cell(self):
        _,q=e.design()
        earlier=e.prior.questions()['cases'][192:]
        old=[r for r in earlier if r['form']==1]
        self.assertEqual(len(q['cases']),320)
        self.assertFalse((e.stop.D/'test').exists())
        for a,b in zip(old,q['cases'],strict=True):
            self.assertEqual(a['text'].removesuffix(e.stop.TAIL[1]),b['text'].removesuffix(e.stop.TAIL[0]))
            self.assertEqual(a['pos'][:3],b['pos'][:3])
            self.assertNotEqual(a['text'],b['text'])
    def test_reject(self):
        q=e.prior.questions()
        with self.assertRaises(ValueError):e.gate(q,dict(scores=e.np.zeros((320,16))))

if __name__=='__main__':unittest.main()

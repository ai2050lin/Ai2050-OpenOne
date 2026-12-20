"""P4456 material, paired sign and failure checks, without a model."""
import unittest
import p4456_birds as bird
from p4456_birds import np

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q=bird.questions()
    def test_split(self):
        rows=self.q['cases']
        self.assertEqual(len(rows),320)
        self.assertTrue({x['noun'] for x in rows[:64]}.isdisjoint(x['noun'] for x in rows[64:]))
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual(a['noun'],b['noun'])
            self.assertEqual(a['order'],b['order'])
            self.assertEqual(a['form'],b['form'])
            self.assertNotEqual(a['gold'],b['gold'])
            self.assertIn(self.q['design']['colors'].index('white'),(a['gold'],b['gold']))
    def test_sign(self):
        y=np.array([2,5,7,-1])
        w=np.array([True,False,False,True])
        ix=np.ones(4,dtype=bool)
        self.assertEqual(bird.signed(y,w,ix).tolist(),[3,8])
        self.assertEqual(bird.signed(y[::-1],w[::-1],ix).tolist(),[8,3])
    def test_gate(self):
        q=self.q
        v=np.zeros((len(q['cases']),16))
        with self.assertRaises(ValueError):bird.check_gate(q,dict(scores=v))
        v[:,11]=[q['design']['choices'][r['gold']][0] for r in q['cases']]
        v[:,13]=1
        self.assertTrue(bird.check_gate(q,dict(scores=v))['passed'])

if __name__=='__main__':unittest.main()

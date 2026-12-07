"""Engineering controls for frozen discovery packet selection; no model weights or corpus required."""
import unittest
import numpy as np
from qwen14_parity_pilot_packets import pick_examples


class PacketSelection(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((180,3),np.float32)
        self.t=np.full((180,3),17)
        self.a[:4,1]=[11,10,9,8]
        self.a[4:8,2]=[-12,-11,-10,-9]

    def test_both_signs_exact_controls_and_repeatability(self):
        for sign,column,begin in (("positive",1,0),("negative",2,4)):
            result=pick_examples(self.a,self.t,sign)
            self.assertEqual(result,pick_examples(self.a,self.t,sign))
            pairs=result[2]
            self.assertEqual([s for s,_ in pairs],[(i,column) for i in range(begin,begin+4)])
            self.assertEqual(len({d for pair in pairs for d,_ in pair}),8)
            for (d,p),(other,q) in pairs:
                self.assertEqual(p,q);self.assertEqual(self.t[d,p],self.t[other,q])
                self.assertEqual(self.a[other,q],0)

    def test_no_unmatched_substitution_or_zero_support(self):
        self.t[:4,1]=np.arange(4)+100
        self.assertTrue(all(c is None for _,c in pick_examples(self.a,self.t,"positive")[2]))
        self.assertEqual(pick_examples(np.abs(self.a),self.t,"negative")[2],[])

    def test_reject_bad_inputs(self):
        for a,t,p in [(self.a[:0],self.t[:0],"positive"),(self.a,self.t[:3],"positive"),
                      (self.a*np.nan,self.t,"negative"),(self.a,self.t,"ambiguous")]:
            with self.assertRaises(ValueError):
                pick_examples(a,t,p)


if __name__=="__main__":
    unittest.main()

"""Isolated arithmetic checks, no model forward, no production observations."""
import unittest
import p4454_contract as c
import p4454_metrics as m
import numpy as np


class Causality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q=c.questions()
        cls.old=cls.q['design']['units']
        cls.rows=cls.q['cases']
        cls.z=np.zeros((416,17408),np.float32)
        cls.z[:,9998]=np.arange(416)%8-4
        for i in cls.old[:10]+list(range(11)):
            cls.z[:,i]=cls.z[:,9998]/2
        cls.w=np.ones(17408)
        cls.w[:11]=2
        cls.ctl=c.choose(cls.z,cls.w,cls.old,cls.rows)
        cls.edit=c.variants(cls.z,cls.w,cls.old,cls.rows,cls.ctl)

    def test_arms(self):
        self.assertEqual(list(self.edit),c.ARMS[1:])
        self.assertEqual(self.ctl['matched'],list(range(8)))
        self.assertNotIn(9998,self.edit['rescue'][0])
        self.assertIn(9998,self.edit['other_rescue'][0])
        self.assertEqual(len(self.edit['drop51'][0]),51)
        self.assertFalse(self.edit['norm0'][1].any())

    def test_means(self):
        for name in ('flat_part','flat_object'):
            y=c.cap.as_float(self.edit[name][1]).ravel()
            self.assertTrue(np.array_equal(y[240:248],self.z[240:248,9998]))
            self.assertEqual(y[2],self.z[2,9998])
        self.assertEqual(c.cap.as_float(self.edit['flat_part'][1])[0,0],-3.5)

    def test_endpoints(self):
        for s in (1,-1):
            d={arm:s*10 for arm in c.ARMS}
            d.update(off=5*s,half=7*s,boost=12*s,rescue=6*s,drop51=2*s,other_rescue=3*s)
            p=m.compare(d)
            self.assertTrue(all(p[k] for k in ('dose','attenuation','restoration','specificity')))
            d.update(norm4=5*s)
            self.assertFalse(m.compare(d)['specificity'])
            d.update(other_rescue=7*s)
            self.assertFalse(m.compare(d)['restoration'])

    def test_counts(self):
        scores=np.zeros((26,416,16),dtype=float)
        scores[:,:,11]=1151
        raw=np.zeros((26,416,48),dtype=float)
        report=m.metrics(self.q,scores,raw,self.z,self.w,self.ctl,self.edit)
        self.assertEqual(report['counts']['1_0_PN']['base']['ties'],40)
        self.assertEqual(report['guards']['whole']['n'],80)
        self.assertEqual(report['guards']['anonymous']['n'],16)
        self.assertEqual(len(report['cases']),16)
        self.assertFalse(report['passed'])
        scores[1,0,0]=1
        with self.assertRaises(ValueError):m.metrics(self.q,scores,raw,self.z,self.w,self.ctl,self.edit)


if __name__=='__main__':unittest.main()

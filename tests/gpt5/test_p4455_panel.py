"""No-model validation of the panel grammar and paired scoring."""
import unittest
import p4455_panel as p
import p4455_scores as m
from p4455_panel import np

class Checks(unittest.TestCase):
    def test_design(self):
        q=p.questions()
        self.assertEqual(p.plan(q)['dataset']['case_count'],832)
        for i,r in enumerate(q['cases']):
            s=q['cases'][i^1]
            self.assertEqual(s['item'],r['item'])
            self.assertEqual(s['role']+r['role'],1)
            self.assertEqual(r['form'],(i%8)//4)
            self.assertEqual(s['order'],r['order'])
            self.assertEqual(r['stage']=='discovery',i<192)

    def test_paired(self):
        u=np.random.default_rng(2).normal(size=192)
        for f in range(2):
            self.assertAlmostEqual(m.paired_share(u,.75*u,f),.25)
            self.assertAlmostEqual(m.paired_share(u,u+3,f),0)

    def test_baseline_cohort(self):
        q={'design':{'colors':['white','blue']}}
        rows=[dict(role=i%2,form=i%8//4) for i in range(640)]
        h={k:np.repeat(np.arange(80)%2,8) for k in p.ARMS}
        h['off'][1::16]=1
        top={k:v.copy() for k,v in h.items()}
        b=np.ones((32,80))
        r=m.per_role(rows,q,h,top,1,b,True)
        self.assertEqual(r['details']['-1']['difference'],.25)
        self.assertFalse(r['passed'])
        h['off'][5::16]=1
        self.assertTrue(m.per_role(rows,q,h,top,1,b,True)['passed'])

    def test_ranking(self):
        q={'design':{'colors':['white','blue'],'choices':[[101],[102]]}}
        cap=p.cap.to_bits
        d=np.zeros((1,192,17408),dtype=float)
        d[0,:,11]=np.random.default_rng(22).normal(size=192)
        d[0,:,12:20]=1
        d[0,:,[7339,15287,9998]]=1
        u=np.zeros_like(d)
        u[0,:,9998]=d[0,:,11]
        x=dict(product=cap(d),up=cap(u))
        y=np.zeros((192,16))
        y[:,11]=101
        y[:,13]=1
        n=np.ones(17408)
        self.assertEqual(m.selection(q,x,x,n,n,n,y)['target'],11)
        y[:,11]=0
        with self.assertRaises(ValueError):m.selection(q,x,x,n,n,n,y)

if __name__=='__main__':unittest.main()

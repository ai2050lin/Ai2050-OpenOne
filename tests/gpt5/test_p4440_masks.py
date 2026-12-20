"""Isolated mask indexing and analytic checks. No model, real samples or archive writes."""
from pathlib import Path
import sys,os,unittest
from unittest.mock import patch
import torch
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import check_write
from p4440_design import ARMS
import p4440_factor as factor
with patch.dict(os.environ,AI2050_TEST_WORK_DIR=str(ROOT/'tests/gpt5/result/p4440')):
    import p4440_path as op
    import p4440_phrase as phrase

class MaskIndex(unittest.TestCase):
    def test_each_edge(self):
        n=12
        def inputs(_e,part):
            h=torch.zeros((2,n,2))
            mask=torch.ones(2,1,n,n,dtype=torch.bool).tril()
            return h,mask,(h,h),None
        rows=[{'ids':list(range(n)),'spans':{'N':[5,6],'P':[8]}},
              {'ids':list(range(n)),'spans':{'P':[5],'N':[8,9]}}]
        with patch.object(op,'inputs',inputs),patch.object(op,'t',torch,create=True):
            _,masks,_=op.masked(None,rows,{'arms':ARMS})
        for case,row in enumerate(rows):
            for arm,mask in zip(ARMS,masks):
                for q in range(n):
                    allowed=set(range(q+1))
                    for k,span in row['spans'].items():
                        if arm=='neutral'+k and q==n-1:allowed-=set(range(1,1+len(span)))
                        if arm=='relay'+k and max(span)<q<n-1:allowed-=set(span)
                        if arm=='isolate'+k and max(span)<q:allowed-=set(span)
                        direct=['noNP','no'+k,'keep'+k]+(['shift17','shift27'] if k=='N' else ['controlP17','controlP27'])
                        if arm in direct and q==n-1:allowed-=set(span)
                    self.assertEqual(set(torch.where(mask[case,0,q])[0].tolist()),allowed,(case,arm,q))
    def test_ridge_without_test_leak(self):
        x=np.eye(6);q=np.array([x[0],x[3]])
        y=factor.ridge(x,q,x)
        self.assertListEqual(y.argmax(1).tolist(),[0,3])
        self.assertTrue(np.allclose(y[0],factor.ridge(x,q[:1],x)[0]))
        self.assertTrue(np.all(np.isfinite(factor.ridge(x*0,q,x))))
    def test_ties_never_count(self):
        s=np.zeros((4,16))
        s[:,11]=[12,17,12,22]
        s[:2,13]=1
        self.assertListEqual(op.classify(s,{'choices':[[12],[22]]}),[0,-1,-1,-1])
    def test_crossed_pair_counts_and_missing_row(self):
        rows=[dict(item=i,order=o,form=x,role_form=y,role=k)
              for i in range(-1,20) for o in ('NP','PN') for x in (0,1) for y in (0,1) for k in (0,1)]
        cfg=dict(foods=[dict(stage='fixture',skin='a',flesh='b') for _ in range(20)],
                 colors=['a','b'],choices=[[12],[22]])
        s=np.zeros((len(rows),16))
        s[:,13]=1
        s[::2,11]=12
        s[1::2,11]=22
        s[::2,0]=1
        s[1::2,1]=1
        result,slots=phrase.evidence(rows,s,cfg)
        self.assertEqual((len(result),len(slots)),(8,160))
        self.assertTrue(all(t['pair']==20 and t['group']==20 for t in result.values()))
        with self.assertRaises(AssertionError):phrase.evidence(rows[:-1],s[:-1],cfg)
if __name__=='__main__':
    check_write(ROOT/'tests/gpt5/result/p4440',1<<20)
    unittest.main()

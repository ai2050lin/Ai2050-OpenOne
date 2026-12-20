"""Isolated fixtures only. Never open a real input, contact the archive or load a model."""
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import tempfile
import unittest
import numpy as np
import p4443_transfer as run
import p4443_restore as arc
import p4443_dose as dose

class Dose(unittest.TestCase):
    @staticmethod
    def example(m,h,ex,leak,norm=2):
        return dose.compare([m,h,ex,leak],['target','other','target','other'],
                            list('abcd'),{'train':[0,1],'test':[2,3]},norm)

    def test_interval_boundary(self):
        self.assertEqual(dose.interval(2,F(1,5),32),dict(eligible=True,reason='possible',lo='1/2',hi='1/2'))
        self.assertFalse(dose.interval(2,F(1,5)+F(1,10**30),32)['eligible'])

    def test_zero_guard(self):
        self.assertEqual(dose.interval(2,0,4)['hi'],'4')
        self.assertFalse(dose.interval(0,0,4)['eligible'])

    def test_mixed_blockers(self):
        self.assertEqual(dose.interval(1,F(1,5),17)['reason'],'budget+spill')
        with self.assertRaises(ValueError):
            dose.interval(1,-1,0)

    def test_fixed(self):
        ex=self.example(1,0,1,-F(1,10))
        self.assertEqual(ex['status'],'fixed_pass')
        self.assertTrue(ex['all']['fixed'])

    def test_train_attenuation(self):
        ex=self.example(2,F(1,20),2,F(4,25))
        self.assertEqual(ex['status'],'train_attenuation_pass')
        self.assertFalse(ex['all']['fixed'])
        self.assertEqual(ex['train_unit'],dict(factor='1/2',passed=True))

    def test_negative_guard(self):
        ex=self.example(2,F(1,20),2,-F(6,25))
        self.assertEqual(ex['all']['worst'],'d')
        self.assertEqual(ex['status'],'excluded_on_ray')
        self.assertEqual(ex['all']['interval']['hi'],'5/12')

    def test_retrospective_interval_cannot_rescue(self):
        ex=self.example(2,0,F(3,2),F(7,50))
        self.assertTrue(ex['all']['interval']['eligible'])
        self.assertEqual(ex['status'],'undemonstrated')
        self.assertFalse(ex['train_unit']['passed'])

    def test_no_direction_or_wrong_sign(self):
        self.assertEqual(self.example(0,0,0,0,0)['status'],'zero_witness')
        self.assertEqual(self.example(2,0,-3,0)['status'],'excluded_on_ray')

    def test_row_overlap(self):
        with self.assertRaises(ValueError):
            dose.compare([1,0],['target','guard'],['a','b'],{'train':[0,1],'test':[0]},1)

    def test_exact_cancellation(self):
        x=np.array([[2.**60,1,-2.**60],[0,0,0],[0,0,0],[0,0,0]])
        v=np.ones(3)
        scores,norm=dose.responses(x,v,F(1,2))
        self.assertEqual((scores[0],norm),(F(1,2),F(3,2)))
        r=dose.rectangle(x,v,F(1,2),[0,1,2,3],scores,['plus','small','minus'])
        self.assertEqual(r['positive']['column'],'plus')
        self.assertEqual(r['negative']['column'],'minus')
        self.assertFalse(r['passes_necessary'])
        with self.assertRaises(ValueError):
            dose.rectangle(x,v,1,[0,1,2,3],scores,['a','b','c'])
        with self.assertRaises(ValueError):
            dose.responses(np.array([[np.nan]]),np.ones(1),1)

    def test_geometry_not_sufficient(self):
        x=np.array([[1.],[0.],[-1.],[0.]])
        y,norm=dose.responses(x,np.ones(1),1)
        self.assertTrue(dose.rectangle(x,np.ones(1),1,[0,1,2,3],y,['u'])['passes_necessary'])
        self.assertFalse(dose.interval(y[0],max(map(abs,y[1:])),norm)['eligible'])

    def test_native_addresses(self):
        cfg=dict(heads=[[32,9],[32,7],[32,11]],units=[189,530])
        self.assertEqual(run.addresses('b32',cfg)[129],'B32/H7/D1')
        self.assertEqual(run.addresses('b34',cfg),['B34/U189','B34/U530'])

class Recovery(unittest.TestCase):
    def test_union(self):
        x=dict(path='a',retention='core',role='questions')
        self.assertEqual(arc.union([x],[x]),[x])
        for bad in (dict(x,path='../out'),dict(x,role='native_field'),dict(x,path='C:x')):
            with self.assertRaises(ValueError):
                arc.union([x],[bad])

    def test_receipt_tampering(self):
        d=dict(archive_state='server_verified',missing_core_roles=[],run_id='id',
               plan_sha256='plan',manifest_sha256='manifest',cleanup_allowed=True)
        r=dict(d,receipt_sha256=arc.digest(d),readback_verified=True)
        arc.receipt_ok(r,'id','plan','manifest')
        for alt in (dict(readback_verified=False),dict(cleanup_allowed=False),dict(run_id='other')):
            with self.assertRaises(ValueError):
                arc.receipt_ok(dict(r,**alt),'id','plan','manifest')

    def test_idempotent_and_stale(self):
        old=dict(artifacts=[1],status='completed')
        final=dict(artifacts=[1,2],status='completed')
        p=dict(run='X',prior=arc.digest(old),artifacts=[1,2],plan=arc.digest({}))
        record=dict(id='X',state='completed',plan={},plan_sha=p['plan'],final=old)
        self.assertEqual(arc.decide(record,p,final),'revision')
        self.assertEqual(arc.decide(dict(record,final=final),p,final),'verify')
        self.assertEqual(arc.decide(dict(record,final=None,state='running'),dict(p,prior=None),final),'finalize')
        for alt in (dict(prior=None),dict(artifacts=[2])):
            with self.assertRaises(ValueError):
                arc.decide(record,dict(p,**alt),final)

def fixtures():
    base=[dict(item=i,noun='watermelon' if i==0 else 'n'+str(i),role=r,form=f,order=o)
          for i in [*range(20),-1] for f in range(2) for o in ['NP','PN'] for r in range(3 if i>=0 else 2)]
    names=[('watermelon',q,g) for q,g in zip([*dose.PARTS,dose.SEED,''],[0,1,2,0])]
    names+=[('spinach','',0)]+[('n'+str(i),'',i%3) for i in range(95)]
    other=[dict(noun=n,query=q,fid=n,gold=g,purpose='part' if q else 'whole',frame=f,language=l)
           for n,q,g in names for f in range(2) for l in ('en','zh')]
    for rows in (base,other):
        for i,r in enumerate(rows):
            r.update(case_id=str(i),ids=[i])
    return [base,other,other]

class Flow(unittest.TestCase):
    def test_swap_and_missing_alias(self):
        rows=fixtures()
        colors=['green','red','black']
        for role in [0,1]:
            g,_,b=run.labels(rows,role,colors,1)
            self.assertEqual(g[248+4*role],'target')
            self.assertEqual((len(b['held']),len(b['v1'])),(124,400))
        rows[1][0]['frame']=1
        with self.assertRaises(ValueError):
            run.labels(rows,0,colors,1)

    def test_mismatched_solutions(self):
        pos={(s,r,f,m):True for s in run.parent.SITES for r in (0,1) for f in (0,1) for m in ('joint','single')}
        for s in run.parent.SITES:
            pos[s,0 if s=='b28' else 1,1,'joint']=False
        self.assertEqual(run.shared_sites(pos)['joint'],[])

    def test_isolated_audit(self):
        tmp=arc.check_write(arc.ROOT/'tests/gpt5_temp',32*2**20)
        with tempfile.TemporaryDirectory(dir=tmp,prefix='p4443_sandbox_') as scratch:
            self.simulate(Path(scratch))

    def simulate(self,root):
        # Two synthetic columns per matrix. All 1048 questions are generated above.
        rows=fixtures()
        src,a,b,w,out=[root/s for s in ('fruit','v1','v2','proof','out')]
        for d in (src,a,b,w,out):
            d.mkdir()
        cfg=dict(heads=[],units=[0,1],colors=['green','red','black'])
        for p,cases in zip((src,a,b),rows):
            q=dict(cases=cases,snapshot='fixture',design=cfg)
            arc.save(p/'questions.json',q)
            arc.save(p/'protocol.json',dict(dataset=dict(content_sha256=arc.digest(q)),analysis=dict(selection=cfg),
                                        acquisition=dict(inputs_sha256=arc.digest([r['ids'] for r in cases]))))
        arc.save(w/'questions.json',arc.read(src/'questions.json'))
        arc.save(w/'conclusion.json',dict(completed=180))
        arc.save(w/'reproducibility.json',dict(manifest='fake'))
        arc.save(root/'analysis.plan.json',dict(fixture=True))
        x=np.array([[int(r['item']==0 and r['role']==k) for k in (0,1)] for r in rows[0]],float)
        external=np.zeros((400,2))
        external[:4,0]=1
        external[4:8,1]=1
        z={}
        with gzip.open(w/'case_results.jsonl.gz','wt',encoding='utf8') as log:
            for role in (0,1):
                for fold in ('pool',0,1):
                    tr=np.array([fold=='pool' or r['form']==fold for r in rows[0]])
                    rec,proof=run.parent.linear_case(x,tr,~tr if fold!='pool' else None,x[:,role]>0)
                    for site in run.parent.SITES:
                        k=f'{site}_0_{role}_{fold}'
                        print(json.dumps(dict(rec,case_id=k,role=role,fold=fold,site=site,noun='watermelon')),file=log)
                        for name,value in proof.items():
                            z[k+'_'+name]=value
            for i in range(150):
                print(json.dumps(dict(case_id=str(i))),file=log)
        np.savez(w/'witnesses.npz',**z)
        with (patch.multiple(run,C=src,A=a,B=b,D=w,addresses=lambda *_:['a','b'],extras=lambda *_:external),
              patch.multiple(run.parent,OUT=root,native=lambda *_:((s,x) for s in run.parent.SITES))):
            report=run.audit(out,lambda _:None,[dict(manifest='fake')])
        self.assertEqual(report['completed'],60)
        self.assertEqual(report['shared_fixed']['joint'],list(run.parent.SITES))
        with gzip.open(out/'case_results.jsonl.gz','rt',encoding='utf8') as f:
            self.assertEqual(sum(1 for _ in f),60*1048)

if __name__=='__main__':
    unittest.main()

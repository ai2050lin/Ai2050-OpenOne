"""Isolated P4451 check. No observed cases, remote API or model access."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import gzip
import json
from fractions import Fraction as F
import p4451_compare as job
from p4451_compare import prior, scores, np
from test_p4447_conflicts import panel


class Compare(unittest.TestCase):
    def test_no_credit_for_large_negative(self):
        code=np.repeat([0,1,2,4,8],[4,4,4,228,8])
        x=np.where(code==0,1.,-1.).reshape(-1,1)
        results=job.split.candidate(x,code)
        cert,proof=results['single_clip']
        stats,rows=scores.audit_method(x,code,'single_clip',cert.record(),proof)
        self.assertEqual(stats['negative_beyond_limit'],244)
        self.assertEqual(F(stats['raw_abs_peak']),16)
        self.assertEqual(F(stats['final_abs_peak']),0)
        self.assertEqual(F(rows[4]['signed_min']),-16)
        self.assertEqual(F(rows[4]['final']),0)
        for bad in [{'upper':'0'},{'norm':'0'},{'status':'excluded'},{'scale':'0'}]:
            with self.assertRaises(ValueError):
                scores.audit_method(x,code,'single_clip',{**cert.record(),**bad},proof)
        with self.assertRaises(ValueError):
            scores.audit_method(x,code,'single_clip',cert.record(),{**proof,'beta':-np.ones(244)})

    def test_input_only_and_wrong_group(self):
        code=np.repeat([0,1,2,4,8],[4,4,4,228,8])
        x=np.zeros((248,2))
        x[:4]=[.5,.5]
        x[4:12]=[1,0]
        x[12:]=[0,1]
        stats={}
        raw,pr=prior.core.bounds.solve(x[:4],x[4:])
        stats['raw'],_=scores.audit_method(x,code,'raw',raw.record(),pr)
        for method,(cert,proof) in job.split.candidate(x,code).items():
            stats[method],rows=scores.audit_method(x,code,method,cert.record(),proof)
            self.assertEqual(stats[method]['parameters'],2 if method=='single_clip' else 4)
            self.assertLessEqual(sum(map(F,stats[method]['branch_norms'])),16)
        self.assertEqual(scores.decision(stats),'split_advantage')
        v=np.array([[0.,8.],[8.,0.]])
        orig=scores.predict(x,v,1,True)[2]
        swap=x.copy()
        swap[[4,12]]=swap[[12,4]]
        self.assertEqual(orig,scores.predict(swap,v,1,True)[2])
        self.assertLess(job.split.candidate(swap,code)['split_clip'][0].upper,1)

    def test_shared_site_needs_both(self):
        def dummy(status):
            return dict(gain=dict(status=status),negative_beyond_limit=0)
        good=dict(raw=dummy('excluded'),single_clip=dummy('excluded'),split_clip=dummy('witness'))
        seq=[dict(case_id='b29_0_'+str(r)+'_pool',site='b29',noun='watermelon',methods=good,
                  decision='split_advantage') for r in (0,1)]
        self.assertTrue(scores.summary(seq)['shared_advantage'])
        self.assertFalse(scores.summary(seq[:1])['shared_advantage'])
        seq[1]['decision']='unresolved'
        self.assertFalse(scores.summary(seq)['shared_advantage'])

    def test_all_cells_serialized(self):
        tmp=job.check_write(prior.archive.ROOT/'tests/gpt5_temp',64*2**20)
        with tempfile.TemporaryDirectory(dir=tmp,prefix='p4451_fixture_') as d:
            source=Path(d)
            out=source/'out'
            out.mkdir()
            rows=panel()
            job.save(source/'questions.json',dict(cases=rows))
            job.save(source/'analysis.plan.json',dict(synthetic=True))
            job.save(source/'conclusion.json',dict(completed=60))
            ds=dict(dataset=dict(content_sha256=job.file_sha(source/'questions.json')))
            x=np.eye(3)[[r['role'] for r in rows]]
            names=['watermelon']+['item'+str(n) for n in range(1,6)]
            with gzip.open(source/'case_results.jsonl.gz','wt',encoding='utf8') as f:
                for site in prior.parent.SITES:
                    for i,name in enumerate(names):
                        for role in (0,1):
                            tag=f'{site}_{i}_{role}_pool'
                            code=prior.core.partition(rows,i,role)
                            rec,raw=prior.core.solve_case(x,code,15)
                            rec['source']='P4441_pool'
                            p=source/('proof_'+tag+'.npz')
                            np.savez(p,**{'m15_'+k:v for k,v in raw.items()})
                            print(json.dumps(dict(case_id=tag,site=site,noun=name,role=role,denominator=1.,
                                code=code.tolist(),proof_file=p.name,sha256=job.file_sha(p),cases=[None]*15+[rec])),file=f)
            with (patch.object(prior.parent,'native',side_effect=lambda *_:iter((k,x) for k in prior.parent.SITES)),
                  patch.object(prior.parent,'NAMES',tuple(names)),patch.object(prior.parent,'OUT',source)):
                stat=job.audit(out,source,source,ds,job.timer(out,120))
                self.assertEqual(stat['cases'],60)
                self.assertEqual(stat['decisions'],{'split_excluded':60})
                self.assertEqual(sum(1 for _ in job.read_rows(out/'responses.jsonl.gz')),60*248)
                # A second read must never solve new candidates or trust recalled results.
                with patch.object(job.split,'candidate',side_effect=AssertionError('unexpected solve')):
                    self.assertEqual(job.recheck(out,source,source,ds,lambda *args:None),stat)
                    p=out/'weights_b28_0_0_pool.npz'
                    p.write_bytes(b'bad sandbox fixture')
                    with self.assertRaises(ValueError):
                        job.recheck(out,source,source,ds,lambda *args:None)
                print('Synthetic end-to-end audit, 60 pools / 120 proposals / 14880 rows, tamper rejected')


if __name__=='__main__':
    job.check_write(job.OUT/'engineering',64*2**20)
    unittest.main()

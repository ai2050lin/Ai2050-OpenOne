"""Synthetic CPU fixtures only. No real questions, activations, GPU, registration or network."""
import gzip, json, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
from fractions import Fraction as F
import p4447_guard_plan as run
import p4447_conflicts as c
import numpy as np

def panel():
    names=['watermelon']+['item'+str(i) for i in range(1,20)]+['unknown']
    return [dict(item=i,noun=names[i],form=a,order=b,role=j,case_id=f'{i}:{a}:{b}:{j}',
              gold=j if i>=0 and j<2 else -1)
            for i in [*range(20),-1] for a in (0,1) for b in ('NP','PN') for j in range(3 if i>=0 else 2)]

def sample(rows):
    x=np.array(rows,dtype=float)
    code=np.array([0,1,2,4,8])
    _,proof=c.solve_case(x,code,15)
    return c.diagnose(x,code,proof)

class Fixture(unittest.TestCase):
    def test_joint_and_incomparable(self):
        records,summary,proofs=sample([[1,1],[1,0],[0,1],[1,1],[0,0]])
        self.assertEqual(summary['joint']['minimal_masks'],[3,4])
        self.assertEqual(summary['joint']['conflicts'],[['other_part','whole'],['other_named']])
        self.assertEqual(records[7]['joint']['status'],'excluded')
        self.assertTrue(records[7]['source'].startswith('exclusion_from'))
        self.assertEqual(len(proofs),16)

    def test_budget_alone(self):
        r,s,_=sample([[1/32],[0],[0],[0],[0]])
        self.assertEqual(s['joint']['minimal_masks'],[0])
        self.assertEqual(s['single']['conflicts'],[['target_or_budget']])
        self.assertEqual(r[0]['guards'],0)
        self.assertEqual(r[6]['source'],'exclusion_from_0')

    def test_joint_survives_single_does_not(self):
        r,s,_=sample([[1,1],[1,-1],[0,0],[0,0],[0,0]])
        self.assertEqual(s['joint']['full'],'witness')
        self.assertEqual(s['single']['minimal_masks'],[1])
        self.assertEqual(sum(i['source']=='witness_from_full' for i in r),15)

    def test_exact_single_boundary(self):
        r,s,_=sample([[10],[1],[-1],[0],[0]])
        self.assertEqual(s['single']['full'],'witness')
        self.assertEqual(F(r[15]['single']['gain']),1)

    def test_equivalent_to_independent_solutions(self):
        rng=np.random.default_rng(4447)
        n=0
        for _ in range(24):
            code=np.array([0,0,1,1,2,4,8,4])
            x=rng.integers(-5,6,size=(len(code),4)).astype(float)
            _,ref=c.solve_case(x,code,15)
            actual,summary,proofs=c.diagnose(x,code,ref)
            for j in range(16):
                a,_=c.solve_case(x,code,j)
                b,_=c.solve_case(x,code,j,proofs[j])
                self.assertEqual(a['single'],b['single'])
                self.assertLessEqual(F(a['joint']['lower']),F(b['joint']['upper']))
                self.assertLessEqual(F(b['joint']['lower']),F(a['joint']['upper']))
                self.assertEqual(actual[j]['joint'],b['joint'])
                n+=1
        print('independent vs reused certificates',n,flush=True)

    def test_no_unresolved_promotions(self):
        r=[dict(mask=m,joint=dict(status='unresolved')) for m in range(16)]
        r[3]['joint']['status']='excluded'
        a=c.certify(r,'joint')
        self.assertEqual(a['minimal_masks'],[])
        self.assertEqual(a['uncertain_minima'],[3])
        self.assertEqual(a['full'],'excluded')
        r[1]['joint']['status']='witness'
        r[2]['joint']['status']='witness'
        self.assertEqual(c.certify(r,'joint')['minimal_masks'],[3])
        r[7]['joint']['status']='witness'
        with self.assertRaises(ValueError):c.certify(r,'joint')
        with self.assertRaises(ValueError):c.certify(r[:-1],'joint')

    def test_whole_is_not_colour_gold(self):
        rows=panel()
        keys,names=c.layout(rows)
        self.assertEqual(len(keys),248)
        for role in (0,1):
            code=c.partition(rows,names['watermelon'],role)
            self.assertEqual([sum(code==i) for i in (0,1,2,4,8)],[4,4,4,228,8])
        rows[2]['gold']=0
        with self.assertRaises(ValueError):c.layout(rows)
        rows=panel()
        rows[-1]['case_id']=rows[0]['case_id']
        with self.assertRaises(ValueError):c.layout(rows)

    def test_equal_scales_frozen(self):
        x,d=c.normalize(np.array([[.5],[.5],[0],[32],[0]]))
        self.assertEqual(d,32)
        r,_=c.solve_case(x,np.array([0,1,2,4,8]),0)
        self.assertEqual(r['joint']['status'],'excluded')
        with self.assertRaises(ValueError):c.normalize([[np.nan]])

    def test_panel_permutation(self):
        rows=panel()
        x=np.array([[1,0] if r['role']==0 else [0,1] if r['role']==1 else [.5,.5] for r in rows])
        for a,y in [(rows,x),(rows[::-1],x[::-1])]:
            tri=list(c.whole_triads(y,c.layout(a)[0]))
            self.assertEqual(len(tri),160)
            self.assertTrue(all(r['result'] for r in tri))

    def test_pipeline_and_drift(self):
        tmp=run.check_write(run.archive.ROOT/'tests/gpt5_temp',32*2**20)
        with tempfile.TemporaryDirectory(dir=tmp,prefix='p4447_fixture_') as root:
            home=Path(root)
            out=home/'audit'
            out.mkdir()
            rows=panel()
            run.save(out/'questions.json',dict(cases=rows))
            run.save(home/'analysis.plan.json',dict(sandbox=True))
            # All synthetic named answers impossible under the full shared feature.
            x=np.ones((248,1),dtype=float)
            table=[]
            proofs={}
            names=['watermelon']+['item'+str(i) for i in range(1,6)]
            for site in run.parent.SITES:
                for i,name in enumerate(names):
                    for role in (0,1):
                        tag=f'{site}_{i}_{role}_pool'
                        code=c.partition(rows,i,role)
                        rec,raw=run.parent.linear_case(x,np.ones(248,dtype=bool),None,code==0)
                        rec.update(case_id=tag,noun=name,site=site,role=role,fold='pool')
                        table.append(rec)
                        proofs.update({tag+'_'+k:v for k,v in raw.items()})
            table.extend(dict(case_id='unused'+str(j)) for j in range(120))
            with gzip.open(home/'case_results.jsonl.gz','wt',encoding='utf8') as f:
                for row in table:print(json.dumps(row),file=f)
            np.savez(home/'witnesses.npz',**proofs)
            with (patch.object(run,'PARENT',home),patch.object(run.parent,'NAMES',tuple(names)),
                  patch.object(run.parent,'OUT',home),
                  patch.object(run.parent,'native',return_value=[(s,x) for s in run.parent.SITES])):
                z=run.audit(out,lambda *args:None)
            self.assertEqual(z['orientations'],800)
            self.assertEqual(z['completed'],60)
            self.assertEqual(z['hypothesis_matches'],[])
            self.assertEqual(sum(z['mask_provenance'].values()),960)
            with gzip.open(out/'case_results.jsonl.gz','rt',encoding='utf8') as f:
                cases=[json.loads(row) for row in f]
            self.assertTrue(all(row['summary']['joint']['minimal_masks']==[1,2,4,8] for row in cases))
            self.assertTrue(all(run.file_sha(out/r['proof_file'])==r['sha256'] for r in cases))
            r=cases[0]
            with self.assertRaises(ValueError):
                run.check_full(table[0],r['site'],r['noun'],r['role'],2,np.array(r['code']),r['cases'][15])
            print('isolated end-to-end 60 pools, 960 masks, 800 oriented comparisons, 60 proof files',flush=True)

if __name__=='__main__':
    run.check_write(run.OUT/'engineering',16*2**20)
    unittest.main()

"""Isolated Boolean and numeric checks only. No research observations."""
from itertools import product
from pathlib import Path
from unittest.mock import patch
import gzip, json, tempfile, unittest
import numpy as np
import p4447_guard_plan as runner
import p4449_guard_review as rev
from test_p4447_conflicts import panel


class GuardReview(unittest.TestCase):
    def test_all_boolean_tables(self):
        # Enumerate 2**16 labelled truth tables. Keep exactly those for which
        # imposing an extra guard never changes "excluded" to "feasible".
        tables=0
        for n in range(2**16):
            ok={m for m in range(16) if n>>m & 1}
            if any(m^bit not in ok for m in ok for bit in (1,2,4,8) if m & bit):
                continue
            tables+=1
            cases={m:'witness' if m in ok else 'excluded' for m in range(16)}
            a=rev.classify(cases)
            bad=[m for m in range(16) if m not in ok and all(m^bit in ok for bit in (1,2,4,8) if m & bit)]
            maximal=[m for m in ok if all(m|bit not in ok for bit in (1,2,4,8) if not m & bit)]
            self.assertEqual(a['minimal'],bad)
            self.assertEqual(a['minimal_deletions'],sorted(15^m for m in maximal))
            self.assertEqual(a['match'],1 in ok and 3 not in ok)
            for hidden in range(16):
                b=rev.classify({**cases,hidden:'unresolved'})
                self.assertTrue(set(b['minimal'])<=set(bad))
                self.assertTrue(set(b['minimal_deletions'])<=set(a['minimal_deletions']))
                self.assertTrue(not b['match'] or a['match'])
                self.assertTrue(b['unknown'] or a['match']==b['match'])
                self.assertTrue(all(x=='unresolved' or x==cases[j] for j,x in enumerate(b['decisions'])))
        print('Monotonic tables',tables,'single masked decisions',16*tables,flush=True)
        self.assertEqual(tables,168)

    def test_whole_alone_vs_joint(self):
        for first,label in [(2,'whole_alone_excludes'),(3,'joint_conflict_only')]:
            report=rev.classify({m:'excluded' if m&first==first else 'witness' for m in range(16)})
            self.assertTrue(report['match'])
            self.assertEqual(report['whole_contrast'],label)

    def test_multi_conflict(self):
        a=rev.classify({m:'excluded' if m&2 or m&4 else 'witness' for m in range(16)})
        self.assertTrue(a['match'])
        self.assertEqual(a['sufficient_alone'],[2,4])
        self.assertEqual(a['minimal_deletions'],[6])
        self.assertFalse(a['restores_alone'])
        b=rev.classify({m:'excluded' if m&3==3 or m&6==6 else 'witness' for m in range(16)})
        self.assertEqual(b['minimal_deletions'],[2,5])
        self.assertEqual(b['restores_alone'],[2])
        self.assertFalse(b['sufficient_alone'])

    def test_no_guard_failure(self):
        a=rev.classify(dict.fromkeys(range(16),'excluded'))
        self.assertEqual((a['minimal'],a['minimal_deletions'],a['whole_contrast']),([0],[],'target_or_budget'))

    def test_missing_or_inconsistent(self):
        case=dict.fromkeys(range(16),'unresolved')
        with self.assertRaises(ValueError):
            rev.classify({**case,15:'witness',1:'excluded'})
        with self.assertRaises(ValueError):
            rev.classify({**case,7:'bad'})
        del case[0]
        with self.assertRaises(ValueError):
            rev.classify(case)
        case.update({0:'witness',3:'excluded'})
        self.assertTrue(rev.classify(case)['unknown'])
        self.assertFalse(rev.classify(case)['minimal_deletions'])

    def test_isolated_evidence_reader(self):
        root=runner.check_write(runner.archive.ROOT/'tests/gpt5_temp',32*2**20)
        with tempfile.TemporaryDirectory(dir=root,prefix='p4449_fixture_') as home:
            base=Path(home)
            out=base/'out'
            out.mkdir()
            rows=panel()
            names=['watermelon']+['item'+str(i) for i in range(1,6)]
            for dest in (out,base):
                runner.save(dest/'questions.json',dict(cases=rows))
            runner.save(base/'analysis.plan.json',dict(sandbox=True))
            # Same-object whole halfway between the part vectors, common formal
            # identity across names. No real inputs used by this fixture.
            x=np.array([[1.,0.] if r['role']==0 else [0.,1.] if r['role']==1 else [.5,.5] for r in rows])
            data,arrays=[],{}
            for site,i,role,fold in product(runner.parent.SITES,range(6),(0,1),('pool',0,1)):
                key=f'{site}_{i}_{role}_{fold}'
                if fold!='pool':
                    data.append(dict(case_id=key))
                    continue
                code=runner.core.partition(rows,i,role)
                rec,proof=runner.parent.linear_case(x,np.ones(248,dtype=bool),None,code==0)
                rec.update(case_id=key,site=site,noun=names[i],role=role,fold=fold)
                data.append(rec)
                arrays.update({key+'_'+k:v for k,v in proof.items()})
            np.savez(base/'witnesses.npz',**arrays)
            with gzip.open(base/'case_results.jsonl.gz','wt',encoding='utf8') as f:
                for rec in data:
                    print(json.dumps(rec),file=f)
            with (patch.object(runner,'PARENT',base),patch.object(runner.parent,'OUT',base),
                  patch.object(runner.parent,'NAMES',tuple(names)),
                  patch.object(runner.parent,'native',return_value=[(s,x) for s in runner.parent.SITES])):
                stats=runner.audit(out,lambda *args:None)
                runner.save(out/'conclusion.json',stats)
                result=rev.verify_artifacts(out,base,runner)
                self.assertEqual(len(result['matches']),10)
                self.assertEqual(set(result['triad_exclusions_by_site'].values()),{160})
                self.assertEqual(result['cases']['b28_0_0_pool']['joint']['minimal'],[3,4,8])
                r=next(rev.read_gzip(out/'case_results.jsonl.gz'))
                r['cases'][0]['joint']['upper']='0'
                with self.assertRaises(ValueError):
                    rev.decisions(r)
                (out/r['proof_file']).write_bytes(b'bad isolated fixture')
                with self.assertRaises(ValueError):
                    rev.verify_artifacts(out,base,runner)
            print('Isolated output review and tamper rejection passed',flush=True)


if __name__=='__main__':
    runner.check_write(runner.BASE/'p4449/engineering',32*2**20)
    unittest.main()

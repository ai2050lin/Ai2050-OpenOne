"""Synthetic pair-order tests. Not a trained-model measurement."""
import itertools
import random
import unittest
from p4447_additive import ceiling

def brute(rows,k):
    return max(sum(perm[a]>=perm[b] for _,a,b in rows if min(a,b)>=0)
               for perm in itertools.permutations(range(k)))

class Orders(unittest.TestCase):
    def test_same_and_different(self):
        r=ceiling([('A',0,1),('B',1,2),('C',2,2)],3)
        self.assertEqual((r['maximum'],r['valid']),(3,3))
        self.assertEqual(r['one_optimal_loss_set'],[])

    def test_reversal(self):
        r=ceiling([('A',0,1),('B',1,0)],2)
        self.assertEqual((r['maximum'],r['minimum_joint_errors']),(1,1))

    def test_three_cycle_no_reversal(self):
        self.assertEqual(ceiling([('A',0,1),('B',1,2),('C',2,0)])['maximum'],2)

    def test_multiplicity(self):
        rows=[('A',0,1),('B',0,1),('C',1,0),('D',0,0)]
        self.assertEqual(ceiling(rows,2)['one_optimal_loss_set'],['C'])

    def test_missing_is_never_a_hit_or_zero_result(self):
        r=ceiling([('A',-1,1),('B',0,1),('C',2,-1)],3)
        self.assertEqual((r['total'],r['valid'],r['maximum']),(3,1,1))
        self.assertIsNone(ceiling([('A',-1,1)],2)['maximum'])

    def test_reject(self):
        for rows in ([],[('A',0,1),('A',1,0)],[('A',-2,1)],[('A',1,2)]):
            with self.assertRaises(ValueError):ceiling(rows,2)

    def test_exhaustive_multisets(self):
        n=0
        for panel in itertools.combinations_with_replacement(list(itertools.product(range(3),repeat=2)),5):
            rows=[(i,*a) for i,a in enumerate(panel)]
            self.assertEqual(ceiling(rows,3)['maximum'],brute(rows,3))
            n+=1
        print('exhaustive 3-colour five-pair panels',n,flush=True)

    def test_six_colours(self):
        rng=random.Random(4447)
        for _ in range(64):
            rows=[(k,rng.randrange(6),rng.randrange(6)) for k in range(20)]
            self.assertEqual(ceiling(rows,6)['maximum'],brute(rows,6))
        print('6-colour panels x independent permutations',64,720,flush=True)

    def test_complete_bidirectional(self):
        rows=[((i,j),i,j) for i in range(11) for j in range(11)]
        r=ceiling(rows,11)
        self.assertEqual((r['maximum'],r['valid'],r['same']),(66,121,11))

if __name__=='__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from deploy.storage_policy import check_write
    check_write(Path(__file__).parent/'result/p4447/engineering',4*2**20)
    unittest.main()

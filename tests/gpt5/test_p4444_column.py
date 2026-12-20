"""Isolated algebra fixtures. No data, model parameters or archive access."""
from bisect import bisect_right
from fractions import Fraction as F
from itertools import product
from random import Random
import unittest
import p4444_column as c

def brute(keys,gaps,z):
    # Independently enumerate all constant-decision cells including both tails.
    cuts=sorted({F(g,v) for g,v in zip(gaps,z) if v})
    if not cuts:
        return set()
    tests=[cuts[0]-1,cuts[-1]+1]+[(a+b)/2 for a,b in zip(cuts,cuts[1:])]
    return {who for t in tests for who in set(keys)
            if all((t*v>g if name==who else t*v<g) for name,g,v in zip(keys,gaps,z))}

def nearest_bf16(x):
    # Used only at non-ties in the isolated integer construction.
    grid=c.bf16_numbers()
    k=bisect_right(grid,x)
    a,b=grid[k-1],grid[k]
    if x-a==b-x:
        raise ValueError('test needs explicit tie rule')
    return min((a,b),key=lambda u:abs(x-u))

class Columns(unittest.TestCase):
    def test_all_three_object_two_alias_signs(self):
        key='AABBCC'
        gaps=(1,2,2,1,3,1)
        for z in product((-1,0,1),repeat=6):
            found=c.endpoints(key,gaps,z)
            self.assertLessEqual(len(found),2)
            self.assertEqual({p.target for p in found},brute(key,gaps,z))
            for p in found:
                t=p.coefficient()
                self.assertTrue(all((t*v>g if k==p.target else t*v<g)
                                    for k,g,v in zip(key,gaps,z)))

    def test_tight_for_every_unit_count_through_eight(self):
        for size in range(1,9):
            keys=list(range(2*size))
            reachable=set()
            for j in range(size):
                z=[0]*(2*size)
                z[2*j:2*j+2]=[1,-1]
                reachable.update(p.target for p in c.endpoints(keys,[1]*len(keys),z))
            self.assertEqual(reachable,set(keys))

    def test_both_orientations_with_guards(self):
        got=c.endpoints('AABBCC',[2,4,1,2,3,5],[4,6,-1,-6,1,-1])
        self.assertEqual([(x.target,x.sign) for x in got],[('A',1),('B',-1)])
        self.assertEqual(c.endpoints('AABB',[1]*4,[4,-1,0,1]),())

    def test_max_activation_is_not_the_endpoint(self):
        got=c.endpoints('ABC',[100,1,8],[10,2,4])
        self.assertEqual([v.target for v in got],['B'])

    def test_same_direction_inadequate_for_both(self):
        self.assertEqual(c.sign_gate({4:[3,4]},{4:[1,2]}),'excluded')
        self.assertEqual(c.sign_gate({4:[1,2]},{4:[-1,-2]}),'not_excluded')
        self.assertEqual(c.sign_gate({4:[1,2]},{4:[0,-2]}),'excluded')

    def test_old_tokens_cannot_be_pooled(self):
        self.assertEqual(c.sign_gate({4:[1]},{5:[1]}),'not_comparable')
        self.assertEqual(c.sign_gate({4:[1],5:[-1]},{4:[-1],5:[1]}),'not_excluded')
        self.assertEqual(c.sign_gate({4:[1],5:[-1]},{4:[-1],5:[-1]}),'excluded')
        with self.assertRaises(ValueError):
            c.sign_gate({4:[]},{4:[1]})

    def test_weak_alias_and_tie(self):
        self.assertFalse(c.endpoints('AAB',[1,1,2],[3,1,2]))
        self.assertFalse(c.endpoints('AB',[1,1],[0,0]))
        with self.assertRaises(ValueError):
            c.endpoints('AB',[1,0],[2,3])
        with self.assertRaises(ValueError):
            c.endpoints('AB',[1,1],[2])

class Rank(unittest.TestCase):
    def test_both_lower_and_upper_are_open(self):
        r=c.token_window([([1,0],2,1),([1,0],1,0)],[0,1])
        self.assertEqual((r.low.edge,r.high.edge),(F(1,2),F(1)))
        self.assertFalse(r.accepts(F(1,2)))
        self.assertFalse(r.accepts(1))
        self.assertTrue(r.accepts(F(3,4)))
        self.assertEqual((r.low.row,r.high.row),(0,1))

    def test_noncolour_can_block_both(self):
        self.assertTrue(c.token_window([([1,0],1,1)],[0,1]).feasible)
        r=c.token_window([([1,0,-1],1,1)],[0,1,2])
        self.assertFalse(r.feasible)
        self.assertEqual((r.low.rival,r.high.rival),(0,2))
        self.assertIsNone(r.example())

    def test_zero_parallel_and_bad_shapes(self):
        z=c.token_window([([2,0],0,1)],[0,1])
        self.assertEqual(z.impossible,(0,0))
        self.assertFalse(z.accepts(100000))
        self.assertFalse(c.token_window([([1,1],2,1)],[2,2]).feasible)
        with self.assertRaises(ValueError):
            c.token_window([([0,1],1,1)],[0,1,2])
        with self.assertRaises(ValueError):
            c.strict_window([])

    def test_local_tenth_neither_sufficient_nor_necessary(self):
        # In both cases the target gains one. Guard response 0.05 vs 0.5.
        for h,g,expected in [(F(1,20),F(1,100),False),(F(1,2),2,True)]:
            r=c.token_window([([F(1,2),0],1,1),([g,0],h,0)],[0,1])
            self.assertEqual(r.accepts(1),expected)

    def test_direct_recompute_compares_every_rival(self):
        rng=Random(4444)
        for _ in range(120):
            u=[[rng.randint(-3,3) for j in range(3)] for k in range(7)]
            gamma=[2,-1,3]
            d=rng.randrange(3)
            prompts=[([rng.randint(-5,5) for _ in gamma],rng.randint(-4,4),rng.randrange(7)) for _ in range(3)]
            def calc(h,z,t):
                return [sum(row[i]*gamma[i]*(a+(t*z if i==d else 0)) for i,a in enumerate(h)) for row in u]
            slides=[row[d]*gamma[d] for row in u]
            r=c.token_window([(calc(h,z,0),z,w) for h,z,w in prompts],slides)
            probes=[F(x,3) for x in range(-5,6)]
            if r.feasible:
                probes.append(r.example())
            for t in probes:
                def ok(p):
                    h,z,w=p
                    y=calc(h,z,t)
                    return y[w]>max(y[:w]+y[w+1:])
                self.assertEqual(r.accepts(t),all(map(ok,prompts)))

    def test_new_weight_not_delta_is_quantized(self):
        r=c.strict_window([(0,1,-1,1024),(0,2,1,-512)])
        self.assertTrue(r.feasible)
        self.assertIsNone(c.weight_candidate(r,1))
        self.assertTrue(r.accepts(c.weight_candidate(r,0)))
        with self.assertRaises(ValueError):
            c.weight_candidate(r,F(1,3))

    def test_bf16_negative_direction_and_subnormals(self):
        grid=c.bf16_numbers()
        self.assertEqual(len(grid),65279)
        self.assertEqual(grid[0],-F(255)*2**120)
        r=c.strict_window([(0,1,0,-1)])
        self.assertEqual(c.weight_candidate(r,0),-F(1,2**133))
        self.assertIsNone(c.weight_candidate(r,grid[0]))
        self.assertEqual(c.weight_candidate(r,1),F(255,256))
        self.assertEqual(c.weight_candidate(c.strict_window([(0,1,1,0)]),2),2)

class Counterexamples(unittest.TestCase):
    def test_two_columns_are_enough_in_real_arithmetic(self):
        for i,j in product(range(1,41),repeat=2):
            gap=c.two_column_margin(i,j)
            self.assertEqual(gap,F(1-2*(i-j)**2,2*i*i-1))
            self.assertEqual(gap>0,i==j)

    def test_million_point_nearest_neighbour_and_bf16_collision(self):
        i=10**6
        a=c.two_column_margin(i,i)
        b=c.two_column_margin(i,i-1)
        self.assertEqual((a,b),(F(1,1999999999999),-F(1,1999999999999)))
        x=lambda q:(nearest_bf16(q),nearest_bf16(q*q))
        self.assertEqual(x(i),x(i-1))
        self.assertEqual(x(i),(999424,1000727379968))
        print('Analytic construction only. Last two ranks:',str(a),str(b),
              'BF16 inputs coincide:',[int(y) for y in x(i)],flush=True)

if __name__=='__main__':
    unittest.main()

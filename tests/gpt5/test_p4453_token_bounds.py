"""Isolated exact checks for censored-token inequalities."""
from itertools import permutations
from fractions import Fraction as F
import random, unittest
from p4453_token_bounds import bound,report


def pair(i,rev=False,length=2):
    top={1:F(4),2:F(1)}
    bottom={1:F(1),2:F(4)}
    if rev:top,bottom=bottom,top
    return dict(item=i,length=length,rows=[dict(top=z,case_id=str(i)+str(j)) for j,z in enumerate([top,bottom])])


class Tests(unittest.TestCase):
    def test_reverse_and_length(self):
        x=[pair(1),pair(2,True,3)]
        self.assertEqual(report(x,{1:0,2:1},True)['score_error_lower_bound'],'3/2')
        self.assertFalse(report(x,{1:0,2:1},True,matched=True)['excluded'])
        self.assertFalse(report(x,{1:0},True)['excluded'])
        self.assertFalse(report([pair(1),pair(2)],{},False)['excluded'])

    def test_unseen_is_not_equal(self):
        x=[pair(1),pair(2,True)]
        # The two colour tokens occupy second place under four different leaders.
        # Without the pooled cap all unseen rivals may reach that same score.
        x[0]['rows'][0]['top']={3:F(5),1:F(4)}
        x[1]['rows'][0]['top']={4:F(5),2:F(4)}
        x[0]['rows'][1]['top']={5:F(8),2:F(7)}
        x[1]['rows'][1]['top']={6:F(8),1:F(7)}
        self.assertFalse(report(x,{},False)['excluded'])
        for p in x:
            for z in p['rows']:
                z['group']=[z['top'].get(k,F(0)) for k in (1,2)]
        self.assertTrue(report(x,{1:0,2:1},True,F(1,4))['excluded'])

    def test_prompt_offset(self):
        x=[pair(1),pair(2,True)]
        for p in x:
            for j,z in enumerate(p['rows']):
                z['top']={k:v+100*p['item']*(-1)**j for k,v in z['top'].items()}
        self.assertEqual(report(x,{},False)['score_error_lower_bound'],'3/2')

    def test_exact_walks(self):
        rng=random.Random(4453)
        for _ in range(48):
            vertices=list(range(5))
            edges={(a,b):dict(weight=F(rng.randrange(-10,11),5)) for a in vertices for b in vertices if rng.random()<0.5}
            brute=F(0)
            for n in range(1,6):
                for c in permutations(vertices,n):
                    cycle=list(zip(c,c[1:]+c[:1]))
                    if all(e in edges for e in cycle):
                        brute=max(brute,sum(edges[e]['weight'] for e in cycle)/n)
            self.assertEqual(bound(vertices,edges)[0],brute)

if __name__=='__main__':unittest.main()

"""Independent bipartite check of material capacity in all nested matching strata."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
from fruit_red_pair_capacity import OUT,read,save,lines

qs=lines(OUT/'questions.jsonl')
result=read(OUT/'conclusion.json')['cohorts']
verified=0
for part,report in result.items():
    joint=None
    for mode in ('common','latin'):
        for frame in (0,1):
            selected=sorted([q for q in qs if (q['mode'],q['frame'],q['cohort'])==(mode,frame,part)],key=lambda q:q['family_id'])
            left=[q for q in selected if 'red' in q['answers']]
            right=[q for q in selected if 'red' not in q['answers']]
            def fields(q):
                return q['botanical_family'],len(q['answers']),len(q['span']),len(q['display'].split())
            for depth,capacity in enumerate(report['panels'][f'{mode}-{frame}']['bounds']):
                allowed=np.array([[fields(a)[:depth]==fields(b)[:depth] for b in right] for a in left],dtype=bool)
                count=(maximum_bipartite_matching(csr_matrix(allowed),perm_type='column')>=0).sum()
                assert count==capacity
                verified+=1
            joint=allowed if joint is None else allowed&joint
    assert (maximum_bipartite_matching(csr_matrix(joint),perm_type='column')>=0).sum()==report['same_pairs_all_four']['upper']
    verified+=1
save(OUT/'verification.json',dict(independent_maximum_matching_checks=verified))
print('Verified',verified,'matching bounds')

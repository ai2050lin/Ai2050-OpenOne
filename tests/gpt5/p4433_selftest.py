"""Isolated structural fixtures. No weights, production archive or real observations."""
import io,os
from unittest.mock import patch
from p4433_design import *
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4433_unit as u
import numpy as np
g=list(groups());assert len(set(x for v in g for x in v['names']))==1152
for i in range(32):
    assert len(set((v['new'],v['old']) for v in g if v['cluster']==i))==12
rows=[dict(**x,case_id=str(i)) for x in g for i in range(15)]
scores=np.zeros((len(g),24,8))
for i,x in enumerate(g):
    scores[i,:3,C.index(x['old'])]=1
    for r in range(3):scores[i,r+3,4+T.index(x['tags'][r])]=1
    for j in range(18):
        a=x['new'] if j%9 in (0,4,8) else x['old']
        scores[i,6+j,C.index(a)]=1
vals={k:scores for k in ['replay','base','constant','pooled']+['m'+str(i) for i in range(1,9)]}
vals['unit']=scores.copy()
vals['unit'][:,16]=0
with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO()):
    m,_=u.summarize(rows,dict(colors=C,tags=T),vals,np.ones((len(g),24)),np.zeros((len(g),24,3)))
assert m['lock']['written']['protect']['adverse']
assert m['lock']['written']['arms']['unit']['off']==192
assert not m['lock']['natural']['joint']['adverse']
assert m['disc']['natural_count']==72 and m['disc']['edited_target']==1
assert m['disc']['natural']['arms']['unit']['j9']==72
print('384 triples, directed colors, target vs protected, ties, 8 controls, cluster decisions OK')

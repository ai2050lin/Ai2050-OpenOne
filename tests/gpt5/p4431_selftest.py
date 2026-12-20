"""Synthetic in-memory engineering checks only. No server or checkpoint access."""
import os, sys, io
from pathlib import Path
from unittest.mock import patch
import numpy as np
import p4431_design as d
from p4431_extra import operations, transition
os.environ['AI2050_TEST_WORK_DIR']=str(d.D)
import p4431_ops as op
from p4431_natural import measure
def synthetic(rows):
    mat=np.zeros((len(rows),6),np.float32)
    for j,r in enumerate(rows):
        gold=d.C.index(r['answer']);mat[j,gold]=8;mat[j,4:]=8,gold
    return mat
d.test()
cfg={'colors':d.C,'color_ids':list(range(4))}
a=list(d.natural(True));b=list(operations())
from p4431_extra import PROGRAMS, TRI
cfg['selection']=dict(programs=PROGRAMS,tri=TRI)
assert transition('红绿黄','ST','')==list('绿黄红')
assert transition('红绿黄','TS','')==list('黄红绿')
assert transition('红绿黄','STS','')==transition('红绿黄','TST','')
assert transition('红红','AS','黄')==transition('红红','SB','黄')
r=synthetic(a)
testtrie=op.tree([dict(ids=x,pos=[0,len(x)-1]) for x in [[1,2,3,4],[1,2,4,6],[1,2,3,8]]])
assert len(testtrie[0])==7
with patch('builtins.open',side_effect=lambda *x,**kw:io.StringIO()),patch.object(np,'savez_compressed'):
    assert measure(a,r,cfg)['all']['j4']==384
    r[2,:4]=r[2,:4].max()
    assert measure(a,r,cfg)['all']['j4']==383
    r=synthetic(b)
    report=op.compare(b,r,r[:,:4],cfg)
    assert report['counts']['lock_triple_order']==[120,120]
    assert report['counts']['lock_part_three']==[120,120]
    assert np.array_equal(report['transition']['S'],np.eye(3)[[1,0,2]])
    assert report['prediction']['compose']['errors']['lockover1'][1]>.99
    assert {r['n'] for r in report['prediction'].values()}=={1632}
print('synthetic trie, tie, J4, permutations, transitions, role matching OK')

from p4431_extra import edits
import p4431_path as path
core=list(edits(3,'all'))[::2]
for frame in range(4):
    for r in edits(frame,'all'):
        a,b=r['parts']
        assert int(r['base'].rindex(a)>r['base'].rindex(b))==r['order']
n=len(core);x=np.zeros((n,2,2,6));y=x.copy()
att=np.zeros((n,2,2,2));addr=np.zeros((n,2,2))
for i,r in enumerate(core):
    x[i,:,:,d.C.index(r['old'])]=8
    for a in (0,1):
        addr[i,a,r['order']^a]=1
        att[i,:,a,r['order']^a]=1
        for b in (0,1):y[i,a,b,d.C.index(r['new'] if a==b else r['old'])]=8
cfg['selection']['diagnostic_only']=False
gate=dict(info=x[:,:,:,:3],nat_info=x[:,:,:,:3],address=addr,att=att,nat_att=att)
score={s:x.copy() for s in ['base','axis05','axis1','axis2','axis4','both','randomK','noise0','noise1','head','nat_head']}
score.update({s:y.copy() for s in ['main','ctrl','swap','rescue','unit','scalar','nat_ctrl','nat_text','nat_swap','nat_rescue','nat_unit','nat_scalar']})
with patch('builtins.open',side_effect=lambda *x,**kw:io.StringIO()):
    rpt=path.evaluate(core,score,{'main':x[:,:,:,0]},cfg,gate,addr[:,:,0])
    assert rpt['lock']['J4'][0]==1 and rpt['lock']['arms']['wrong']['joint']==0 and rpt['lock']['arms']['auto']['joint']==1
    assert rpt['lock']['arms']['bias8']['joint']==0 and rpt['lock']['natural_source']==1 and rpt['lock']['D'][0]==16
    assert rpt['lock']['entity_U95_iid']<.05 and rpt['confirm']['entity_U95_iid']>.05
    import json
    json.dumps(rpt,allow_nan=False)
print('synthetic address, four-question gate, no global bias pass, hierarchical bootstrap and exact risk bound OK')

from p4431_dimensions import generate,VALUES
import p4431_scale as scale
cases=list(generate())
vals=''.join(VALUES)
z=np.zeros((len(cases),8))
for j,r in enumerate(cases):
    i=vals.index(r['answer'])
    z[j,i]=3
    z[j,-1]=i
    r['ids']=[0,1]
with patch('builtins.open',side_effect=lambda *x,**kw:io.StringIO()),patch.object(np,'savez'):
    test=scale.compare(cases,z,dict(colors=vals,color_ids=list(range(6))))
    assert test['metrics']['lock3']['j4']==[[60,60]]*3
    assert test['metrics']['lock3']['other_attribute_same_part']==[720]*3
    assert test['prediction']['48-1-match']['errors']['lock3'][1]>.99
print('synthetic attribute width, cross-attribute damage and equality controls OK')

import p4431_steps as steps
from p4431_steps_design import generate
rows=list(generate())
with patch('builtins.open',side_effect=lambda *x,**kw:io.StringIO()):
    z=synthetic(rows)
    controls=steps.compare(rows,z,cfg)['counts']['lock_valid']
    assert controls['number_order']==controls['raw_repeat']==controls['reset_order']==120
    assert not controls['number_order_gain']
print('synthetic step markers and restart OK')


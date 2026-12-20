"""Pure in-memory structural tests with no real data or checkpoint access."""
import os,io
import numpy as np
from unittest.mock import patch
from p4432_design import *
os.environ['AI2050_TEST_WORK_DIR']=str(D)
import p4432_plain as p
assert perm('ST')==[1,2,0] and perm('TS')==[2,0,1] and perm('STS')==perm('TST')==perm('U')
facts0=list(facts());assert len({w for r in facts0 for w in r['names']})==288
assert all(len({f['init'] for f in facts0 if f['g']==g})==24 for g in range(24))
rows=[x for r in facts0[::24] for x in plain(r)]
assert len(set(r['text'] for r in rows))==len(rows)
cfg=dict(colors=C,color_ids=list(range(4)))
def fake(rows):
    z=np.zeros((len(rows),6));y=p.truth(rows,cfg)
    z[np.arange(len(y)),y]=9;z[:,-1]=y
    return z
z=fake(rows)
a=np.ones((2,len(rows),2,3))*-10
for i,r in enumerate(rows):a[1,i,0,r['init'].index(r['answer'])]=0
with patch('builtins.open',side_effect=lambda *args,**kw:io.StringIO()):
    report=p.evaluate(rows,z,a,cfg)
    assert report['frozen']['step_head']==[1,0]
    for s,t in report['metrics'].items():
        assert t['n']==t['order']==t['eligible']==t['repeat']
        assert t['table']['ST']['composition']==1 and t['table']['ST']['last']<1
    json.dumps(report,allow_nan=False)
    z[0,:4]=0;assert p.forced(z)[0]==-1
print('24 domains, 288 names, 24 permutations, composition, ties and head selection OK')

import p4432_more as more
import p4432_note as note
tests=[f for f in facts0 if not f['trial']]
answers={r['case_id']:dict(pred=C.index(r['answer'])) for f in tests for r in plain(f)}
notes=[r for f in tests for r in more.note_rows(f,answers)]
z=fake(notes)
for j,r in enumerate(notes):
    if r['arm'] in ('blank','wrong','stale'):z[j,:4]=0
    if r['arm']=='wrong':assert r['answer']!=r['implied']
with patch('builtins.open',side_effect=lambda *args,**kw:io.StringIO()):
    cfg['frozen']=report['frozen']
    m=note.middle_report(notes,z,np.full((len(notes),2,6),-5.),cfg)
    assert m['metrics']['lock']['interval']==[1,1] and m['metrics']['lock']['gate']
    assert m['metrics']['confirm']['table']['own']['eligible_joint']==32
    json.dumps(m,allow_nan=False)
print('paired right/wrong/own and domain/triple bootstrap OK')

import p4432_address as ad
tests=[f for f in facts0 if f['trial']<3]
n=len(tests)
rows=[{**f,'old':'红','new':'黄','case_id':f['family_id']+a+str(i),'role':i,'cue':a} for f in tests for a in ['name','tag','query'] for i in range(3)]
qk=np.zeros((2,n,3,6,2,3,3))
scores=np.zeros((n,3,3,6));scores[:,:,:,0]=1
base=scores[:,0].copy()
for i,f in enumerate(tests):
    for slot,r in enumerate(f['order']):
        qk[1,i,0,[r,3+r],0,2,slot]=5
        scores[i,slot,r,1]=3
score={s:scores.copy() for s in ['main','cut','ctrl','scalar','other','rotate','unit']}
score.update(base=base,random=np.zeros_like(scores))
with patch('builtins.open',side_effect=lambda *args,**kw:io.StringIO()),patch.object(np,'savez_compressed'):
    z=ad.addr_report(rows,score,qk,{},cfg)
    assert z['metrics']['lock']['addresses']['tag']==[1.,1.] and z['metrics']['lock']['table']['cyclic']['count']==0
    assert z['metrics']['lock']['table']['auto_tag']['passed']==144 and not z['gate']
    json.dumps(z,allow_nan=False)
print('physical addressing, all nine, independent risk and controls OK')

import p4432_chain as ch
rows=[r for f in tests for r in plain(f) if r['key'] in ('S','T','ST','TS')]
for j,r in enumerate(rows[:12]):
    r.update(ids=[1,2,3,4,5,j+7],pos=[0,1,2,5])
names=['base','sham','compose','reverse','uniform','oracle','inverse','cut','neighbor','mute']
cfg.update(head=[2,1],arms=names)
_,_,mask,loc=ch.repeated(rows[:12],10)
assert mask.shape==(125,125) and mask[loc[:,:,-1]].sum(-1).min()==6
arr=fake(rows).reshape(n,1,12,6).repeat(10,axis=1)
arr[:,:2,6:,:4]=0;arr[:,3:,6:,:4]=0
with patch('builtins.open',side_effect=lambda *args,**kw:io.StringIO()):
    y=ch.chain_report(rows,arr,np.zeros((n,10,12)),np.zeros((n,12,9)),cfg)
    assert y['metrics']['lock']['gate'] and y['metrics']['confirm']['interval']==[1.,1.]
    json.dumps(y,allow_nan=False)
print('isolated leaf masks, same single-step outputs and paired route intervention scoring OK')

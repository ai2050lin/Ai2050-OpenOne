"""Joint common-to-both form stability. Identity and color are separate outcomes.
Conditional sign-symmetry diagnostic, not an IID or exact randomized-treatment claim.
"""
from p4554_base import *
from p4554_rank import pockets
def run(d,store):
    z=load54('rank','patterns');keys=z['source'].tolist()
    ab,bank,sets=pockets()
    require(np.array_equal(ab,z['pair']),'same owners')
    rows=[];cases=[]
    scores=z['contrast']
    rng=np.random.default_rng(4554)
    items=docs54()['test'];top=load54('windows','signals')['top'][...,0]
    truth=np.array([v['gold']for v in bank])
    actual=(top==truth[:,None,None]).all((1,2))
    for tag,m,agg in sets:
        if tag['group']not in ['strict','strictSame','strictDiff','four']:continue
        src=np.flatnonzero(m);fam=np.array([items[i]['family']for i in src]);gen=np.array([items[i]['genus']for i in src])
        f,fi=np.unique(fam,return_inverse=True)
        _,gi,cnt=np.unique(gen,return_inverse=True,return_counts=True)
        weight=1./cnt[gi]/len(cnt)
        weights=np.eye(len(f))[fi]*weight[:,None]
        # Weight genera equally, flip all pairs in a family together. Two signs for each plant pair share the same swap.
        flip=rng.choice([-1.,1.],(20000,len(f)))
        sign=2*score49(scores[:,src])-1
        for criterion in ['mean','every']:
            z0=2*score49(scores[:,src].mean((-1,-2)))-1 if criterion=='mean'else sign.reshape(len(keys),len(src),-1)
            joint=(z0==1).all(-1);opposite=(z0==-1).all(-1)
            signed=(joint*1.-opposite)
            byfam=signed@weights
            obs=byfam.sum(-1)
            null=flip@byfam.T
            diff=null-null[:,:1]
            peak=null.max(1)
            for j,k in enumerate(keys):
                v=dict(**tag,test=criterion,source=k,right=int(joint[j].sum()),reverse=int(opposite[j].sum()),
                    score=obs[j],p=(1+(null[:,j]>=obs[j]-1.e-10).sum())/20001,
                    pmax=(1+(peak>=obs[j]-1.e-10).sum())/20001,
                    pOver0=(1+(diff.max(1)>=obs[j]-obs[0]-1.e-10).sum())/20001)
                rows.append(summary49(v,agg,dict(margin=signed[j],vsInput=signed[j]-signed[0])))
        if tag['group']!='strict':continue
        for route in ['diffColor','diffBreak','diffEnd','name']:
            selected=np.array([keys.index(route+str(j))for j in ([12,20,28]if route!='name'else [12,20,24])])
            risk=sign[selected]
            always=(risk==1).all((0,2,3,4))
            wrong=(risk==-1).all((0,2,3,4))
            for a,i in enumerate(src):
                u,v=ab[i]
                cases.append(dict(pair=i,route=route,names=items[i]['names'],right=int(always[a]),wrong=int(wrong[a]),
                    same=int(items[i]['same']),input=int((sign[0,a]==1).all()),gold=items[i]['gold'],
                    ok6=[int(actual[u]),int(actual[v])],top=top[[u,v]].tolist()))
    for k,a in [('joint',rows),('cases',cases)]:check41(d,k+'.csv',a,store)
if __name__=='__main__':
    spec=dict(SPEC,analysis="Pre-output robustness audit. Strict subset: both common-scientific directions against same-genus rival, both scientific forms, average or all template pairs. Test imbalance jointly correct minus jointly reversed (not .25), plus over input. Conditional null of family-level sign symmetry with 20000 draws; max over all 64 sources within each panel/test, no blanket correction across panels. Not random assignment. Descriptive stable case requires 24 signs at 12,20,28 or 12,20,24 for old name grid. No outcome filtering.")
    calc(protocol('stability',spec,['suffix','rank','stability'],['rank','windows']),run)

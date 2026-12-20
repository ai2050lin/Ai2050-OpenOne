"""Can subtracting two name-density effects help global and within-genus selection?"""
import p4524_base  # Initialize legacy imports before adding another level on Windows.
from p4525_behavior import *

def adjust25(s):
    R=np.partition(s,-10,axis=2)[:,:,-10:].mean(2)
    C=np.partition(s,-10,axis=1)[:,-10:,:].mean(1)
    return s-.5*(R[:,:,None]+C[:,None,:])

def identify25(s):
    target=s.diagonal(axis1=1,axis2=2)
    rows=s.copy();idx=np.arange(s.shape[1]);rows[:,idx,idx]=-np.inf
    # One unknown name as a query at a time. Every other species is a competitor.
    x=1+(rows>=target[:,:,None]-1.e-7).sum(2)
    y=1+(rows>=target[:,None,:]-1.e-7).sum(1)
    return np.stack([x,y],2).transpose(1,0,2)

def identity25(q,log):
    m,fields,z,y,w,f,masks=data25(q);n=len(y)
    pairs=pairing21(m,range(n));i,j=pairs.T;same=y[i]==y[j]
    stable=(w==y[:,None,None]).all((1,2))
    G={}
    for k,rep in [('chars',lambda x:grams24(x['noun'])),('tokens',seq24)]:
        A=binary24([rep(x)for x in fields[::4]],[rep(x)for x in fields[2::4]])
        G[k]=np.stack([A,A])
    for h,(tag,l,pos)in enumerate([('static',0,0),('name12',12,0),('answer34',34,3)]):
        V=B17(np.load(D25/f'hs{l}.npy')[:,pos]).astype(float).reshape(n,2,2,-1)
        V=unit23(V-V.mean(0))
        G[tag]=np.stack([V[:,0,r]@V[:,1,1-r].T for r in range(2)])
        log(tag,h+1,5)
    matrices={};tests={};ranks={};flags={};eqerr={}
    for key,S in G.items():
        base=None
        for method,V in [(key,S),(key+'_adjusted',adjust25(S))]:
            matrices[method]=V
            rank=identify25(V);ranks[method]=rank
            ok=(rank==1).all((1,2));flags[method]=ok
            hit=np.minimum(V[:,i,i],V[:,j,j])
            miss=np.maximum(V[:,i,j],V[:,j,i])
            strong=(hit>miss+1.e-7).all(0)
            delta=V[:,i,i]+V[:,j,j]-V[:,i,j]-V[:,j,i]
            if base is None:base=delta
            else:eqerr[key]=float(abs(delta-base).max())
            assignment=np.where(abs(delta)<=1.e-7,.5,(delta>0).astype(float)).mean(0)
            tests[method]=np.column_stack([strong,assignment,ok[i]&ok[j]])
    need(max(eqerr.values())<1.e-10,'additive correction identity')
    log('two-way ranking',4,5)
    base='answer34_adjusted';gates={};summary=[]
    for group in ['all','disjoint','held','heldDisjoint','strong','strongDisjoint','common','syn']:
        mask=masks[group];families=f[mask]
        if not len(families):continue
        checked={}
        for method,ok in flags.items():
            r=ranks[method][mask]
            row=dict(scope=group,method=method,n=len(r),families=len(set(families)),correct=int(ok[mask].sum()),
                     forward=int((r[:,:,0]==1).all(1).sum()),reverse=int((r[:,:,1]==1).all(1).sum()),
                     worstMedian=float(np.median(r.max((1,2)))),colorAndRank=int((ok&stable&mask).sum()))
            for label,v in [('rate',ok),('gainToMain',flags[base].astype(float)-ok)]:
                row[label],row[label+'Lo'],row[label+'Hi']=confidence24(v[mask],families)
            if method in ('chars','chars_adjusted','tokens','tokens_adjusted','answer34'):
                checked[method]=row['gainToMain']>.05 and row['gainToMainLo']>0
            summary.append(row)
        if group in ('disjoint','heldDisjoint'):
            gates[group]=all(checked.values())and len(set(families))>=10 and stats25([m['a'][k]for k in np.flatnonzero(mask)])['genera']>=20
    relative={}
    for group,mask in [('same',same),('different',~same),('disjointSame',same&masks['disjoint'][i]&masks['disjoint'][j]),('sameRight',same&stable[i]&stable[j])]:
        if not mask.any():continue
        out={}
        for method,S in tests.items():
            distribution,size=dist21(m,pairs[mask],S[mask])
            row=dict(**size,strictN=int(S[mask,0].sum()),globalN=int(S[mask,2].sum()))
            for x,label in enumerate(['strict','assignment','global']):ci21(row,label,distribution[:,x])
            out[method]=row
        relative[group]=out
    cases=[]
    for k,v in enumerate(m['a']):
        row=dict(taxon=v['taxon'],alias=v['alias'],kind=v['kind'],family=v['family'],genus=v['genus'],
            right=bool(stable[k]),disjoint=v['disjoint'],held=bool(masks['held'][k]))
        for key,v0 in ranks.items():row[key]=int(v0[k].max())
        cases.append(row)
    archive20(Q25,pairs=pairs,**matrices,**{'rank_'+k:x for k,x in ranks.items()})
    log('gates',5,5)
    return dict(reference=base,gates=gates,identityPass=len(gates)==2 and all(gates.values()),relative=relative,cancellation=eqerr,
        limit='Both names supplied as unlabeled banks. Densities include all 583, not out-of-bank generalization. gainToMain = adjusted answer34 minus row. Signed pair sums invariant to additive offsets. Opposite orders require both directions, never infer a learned address from relative matching.'),cases,summary

if __name__=='__main__':
    stage25(Q25,identity25,'Capture plan. Symmetric top-10 correction on each unlabelled bank, including lexical controls. Strict rank across both query directions and opposite layouts. Same-genus strict and assignment are diagnostics. No trial-level use of pairing information.',[V25,N25,G25],['p4525_capture.py','p4525_behavior.py'])

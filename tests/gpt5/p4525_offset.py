"""P4525 diagnostic. A necessary bound for hue-wise additive corrections, with no bias selected or fitted."""
import p4524_base
from p4525_contrast import *
O25=R25/'offset'

def bound25(L,H,y,i,j,mask):
    # Intervals are open. Equal ends are counted BEFORE starts. Only relative biases matter.
    bins=defaultdict(list)
    for k in np.flatnonzero(mask&(L<H)):
        a,b=int(y[i[k]]),int(y[j[k]])
        lo,hi=L[k],H[k]
        if a>b:a,b,lo,hi=b,a,-hi,-lo
        bins[a,b].extend([(lo,1),(hi,-1)])
    bound=0
    for key,events in bins.items():
        depth=best=0
        for val,change in sorted(events):
            depth+=change;best=max(depth,best)
        need(depth==0 and best>0,'interval')
        bound+=best
    return bound

def offset25(q,log):
    m,fields,z,y,w,f,masks=data25(q)
    V=np.load(C25/'local/panel.npz')
    pairs=V['pairs'];i,j=pairs.T
    a=V['A'];b0=V['B'];D=a+b0
    # Let B add to the logit of color A relative to color B. Need a+B>0 AND b-B>0.
    L=(-a).max((1,2));H=b0.min((1,2))
    feasible=L<H
    raw=(L<0)&(H>0);positive=(D>0).all((1,2))
    # Order-specific common biases would each still have to work across both name variants.
    perOrder=((-a).max(1)<b0.min(1)).all(1)
    perName=((-a).max(2)<b0.min(2)).all(1)
    need(np.all(~raw|feasible) and np.all(~feasible|(perOrder&perName)) and np.all(~(perOrder|perName)|positive),'order')
    rows=readcsv16(C25)
    out=[]
    for k,v in enumerate(rows):
        out.append(dict(A=v['A'],B=v['B'],colorA=v['colorA'],colorB=v['colorB'],genus=v['genus'],family=v['family'],minA=float(-L[k]),
            minB=float(H[k]),jointWidth=float(H[k]-L[k]),sameShift=bool(feasible[k]),raw=bool(raw[k]),twoOrders=bool(perOrder[k]),
            twoNames=bool(perName[k]),fourShifts=bool(positive[k]),exact=v['bothExact']))
    log('all shifts',1,3)
    summary=[]
    for key,mask in masks.items():
        use=mask[i]&mask[j]
        if not use.any():continue
        summary.append(dict(scope=key,n=int(use.sum()),four=int((positive&use).sum()),byOrder=int((perOrder&use).sum()),
             byName=int((perName&use).sum()),separatePair=int((feasible&use).sum()),bothZero=int((raw&use).sum()),
             globalBound=bound25(L,H,y,i,j,use),negativeOnly=int(((D<0).all((1,2))&use).sum()),
             mixedOrTie=int(((D.min((1,2))<=0)&(D.max((1,2))>=0)&use).sum())))
    log('upper bound',2,3)
    # Cross-reference strength was a secondary signal. Check dependence on the one fully correct genus.
    use=masks['strong'];success=set(f[i[V['exact']]])
    need(success=={'Saxifragaceae'},'observed family')
    stats={}
    for key,sub in [('strong',use),('removeFamily',use&(f!='Saxifragaceae')),('strongDisjoint',use&masks['disjoint'])]:
        tab,F=distribution25(m,y,z[:,:,:,:11].astype(float),w,np.flatnonzero(sub))
        av=tab.mean(0)
        score=np.where((w==w[:,:1,:1]).all((1,2)),w[:,0,0],-1)
        check=shuffled24(sub,y,score,[group16(m,k)for k in range(len(y))])
        stats[key]=dict(n=len(tab),families=len(set(F)),matched=check,mean=float(av[0,4]),p=float((av[:,4]>=av[0,4]-1.e-12).mean()),
                        forward=float(av[0,0]),forwardP=float((av[:,0]>=av[0,0]-1.e-12).mean()))
    archive20(O25,L=L,H=H,perName=perName,perOrder=perOrder)
    log('sensitivity',3,3)
    return dict(sensitivity=stats,bound=summary[0],limit='Exploratory after the observed pairing. Bounds only on strict two-reference group-logit preference, not on raw vocab top-1, nonlinear or entity-dependent interventions. Per-color-pair relaxation need not give simultaneously attainable global offsets. No biases fitted or used.'),out,summary

if __name__=='__main__':
    stage25(O25,offset25,'After 320 positive but one absolute pair. Analytic test with all possible additive group offsets. Intersect four strict two-color preference intervals, compute independent upper envelopes per unordered hue pair. Do not fit a bias or retry the model. Remove observed sole success family from stronger-reference sensitivity estimates, not a new holdout.',[C25,V25,G25,N25],['p4525_contrast.py','p4525_behavior.py','p4525_capture.py'])

"""Matched edge contrast. Exclude entire pair if either name has no eligible boundary."""
from p4557_base import *
from p4557_border import ARMS
def run(d,store):
    mat=doc();sub=mat['subjects'];pairs=mat['pairs'];ij=np.asarray([x['ids']for x in pairs])
    z=field('border');geo=z['sim'].astype(float)
    ok=(z['boundary'].reshape(-1,4)>0);pair=ok[ij].all((1,2))
    checks=z['checks'].transpose(0,1,4,2,3,5).reshape(8,len(sub),4,3,3,5)
    rows=[];diag=[];examples=[]
    for name,keep in [('both',pair),('scienceOnly',np.ones_like(pair))]:
        sel=np.flatnonzero(keep)
        for tag,v,agg in sets([pairs[i]for i in sel]):
            ii=sel[v]
            # Secondary all-pair stratum explicitly allows different eligibility for the common names.
            for mode,k in enumerate(['cut','mass','size']):
                h=geo[[0,1+3*mode,2+3*mode,3+3*mode]][:,ii]
                F,L,B,R=score49(h).mean(2)
                _,l,b,r=h.mean(2)
                fa=(L+R)*.5
                rows.append(add(dict(**tag,subset=name,mode=k),agg,
                    dict(F=F,left=L,right=R,boundary=B,flank=fa,adv=B-fa,leftAdv=B-L,rightAdv=B-R,
                        loss=F-fa,crossLoss=F-B,cosAdv=b-(l+r)*.5),{}))
                if name=='both':
                    m=checks[:,:,:,mode][:,ij[ii]].mean((0,2,3))
                    for j,side in enumerate(['left','boundary','right']):
                        a,c,nrm,target,actual=m[:,j].T
                        diag.append(add(dict(**tag,mode=k,side=side),agg,dict(native=a,removed=c,full=nrm,intended=target,actual=actual),{}))
    for i,s in enumerate(sub):
        if s['code']not in ['CAVE8','SIDI2','SACA8','LIPR','TRCE9']:continue
        idx=np.flatnonzero((ij==i).any(1))
        for j,key in enumerate(ARMS):
            examples.append(dict(code=s['code'],eligible=int(ok[i].all()),arm=key,pairs=len(idx),
                correct=float(score49(geo[j,idx]).sum()),eligiblePairs=int(pair[idx].sum()),correctMatched=float(score49(geo[j,idx[pair[idx]]]).sum())))
    for tag,v in [('contrast',rows),('check',diag),('examples',examples)]:check41(d,tag+'.csv',v,store)
if __name__=='__main__':
    spec=dict(SPEC,contrast="Primary both names bracketable for each owner, average flank outcomes vs cross-boundary. Report each flank and dose separately. Secondary scienceOnly means require only scientific form eligible, no unpaired form inference from that row. Pair cosine polarity and signed margins. Main decision uses both only.")
    calc(protocol('bracket',spec,['bracket','border'],['border']),run)

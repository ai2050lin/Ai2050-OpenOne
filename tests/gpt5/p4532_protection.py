"""Do not mix ranking events with quantitative protection or true flower answers."""
import p4524_base
from p4532_transfer import *
def protect32(q,log):
    m=panel28(M32);pred=panel28(F32);r,meta=samples29();allrows=readcsv16(M31)
    out=[];rows=[];comparison=[];details={};pan={}
    for h,key in enumerate(METHODS32):
        V=pred[key]
        for pool,(ids,ix)in sides31(m).items():
            n=len(ids);idx=np.arange(n);six=m['six'][ids];prior=m['group'][ids]
            family=[r[i]['family']for i in ids]
            gen=np.array([r[i]['family']+'_'+r[i]['genus'] for i in ids])
            sameGen=(gen[:,None]==gen)&~np.eye(n,dtype=bool)
            same=sameGen&(meta['gold'][ids,None]==meta['gold'][ids]);diff=sameGen&~same
            strong=np.array([r[i]['strong']=='True'for i in ids])
            signals=[];others=[];prim=[];success=[];winners=[];alerts=[];fails=[]
            for k,role in enumerate(ROLE32):
                Q=fold32(m,ids,ix,k)
                X=V[k][np.ix_(ids,Q)]
                independent,shared=probabilities31(X)
                # Best other score per input, using logits for the rank margin.
                own=m['owner'][Q][None,:]==ids[:,None]
                top=rivals31(X)
                low=np.where(own,shared,np.inf).argmin(1)
                high=np.where(~own,shared,-np.inf).argmax(1)
                y=shared[idx,low];z=shared[idx,high]
                p=shared[:,:2*n].reshape(n,n,2)
                target=p[idx,idx].min(1)
                other=p.max(2);np.fill_diagonal(other,0.)
                margin=(X-top)[:,:2*n].reshape(n,n,2)[idx,idx].min(1)
                win=margin>1e-7
                signals.append(y);others.append(z);prim.append(target)
                winners.append(win);alerts.append(other>.10)
                success.append(((X>top+1e-7)|~own).all(1))
                fails.append(np.stack([Q[low],Q[high]]))
                rows.append(dict(pool=pool,method=key,query=role,n=n,primaryRank=int(win.sum()),allRank=int(success[-1].sum()),
                    ordered=int((y>z+1e-7).sum()),on=int((y>=.5).sum()),safe=int((z<=.1).sum()),
                    passGate=int(((y>=.5)&(z<=.1)).sum()),withSix=int(((y>=.5)&(z<=.1)&six).sum()),
                    meanPrimary=float(target.mean()),sameOff=int((same&alerts[-1]).sum()),samePairs=int(same.sum()),
                    diffOff=int((diff&alerts[-1]).sum()),diffPairs=int(diff.sum())))
            L=np.stack(signals);H=np.stack(others);B=np.stack(prim);I=np.stack(fails)
            low=L.min(0);high=H.max(0);a=L.argmin(0);b=H.argmax(0)
            # Distinguish one fixed threshold across rotations from individually ordered folds.
            ok=(low>=.5)&(high<=.1);anyOff=np.stack(alerts).any(0)
            flags=dict(primaryRank=np.stack(winners).all(0),allRank=np.stack(success).all(0),
                ordered=low>high+1e-7,on=low>=.5,safe=high<=.1,passGate=ok,withSix=ok&six)
            details[pool,key]=flags
            rows.append(dict(pool=pool,method=key,query='joint',n=n,**{k:int(v.sum())for k,v in flags.items()},
                meanPrimary=float(B.min(0).mean()),sameOff=int((same&anyOff).sum()),samePairs=int(same.sum()),
                diffOff=int((diff&anyOff).sum()),diffPairs=int(diff.sum())))
            ready=ok&strong&six
            pan[pool+'_'+key+'_jointPairs']=np.array([(mask&ready[:,None]&ready).sum()//2 for mask in (same,diff)])
            for j,i in enumerate(ids):
                u=int(I[a[j],0,j]);v=int(I[b[j],1,j])
                out.append(dict(pool=pool,method=key,code=r[i]['code'],six=bool(six[j]),group=int(prior[j]),on=low[j],off=high[j],
                      minRole=ROLE32[a[j]],maxRole=ROLE32[b[j]],weakest=u,rival=v,other=allrows[m['ids'][v]]['code'],
                      primaryMinimum=ROLE32[B[:,j].argmin()],**{k:bool(t[j])for k,t in flags.items()if k not in ('on','safe')},
                      **{name:float(B[z,j])for z,name in enumerate(ROLE32)},**{name+'Hit':bool(winners[z][j])for z,name in enumerate(ROLE32)}))
            pan[pool+'_'+key]=np.stack([L,H,B,np.array(winners,float)])
        log(key,h+1,len(METHODS32))
    for pool,(ids,_)in sides31(m).items():
        W=draw14([r[i]['family']for i in ids]);W=W/W.sum(1,keepdims=True)
        for key in METHODS32:
            for score in ('primaryRank','allRank','ordered','passGate'):
                a=details[pool,'align'][score];b=details[pool,key][score]
                row=dict(pool=pool,competitor=key,metric=score,gained=int((a&~b).sum()),lost=int((b&~a).sum()))
                ci21(row,'gain',W@(a.astype(float)-b.astype(float)))
                comparison.append(row)
    archive20(P32,**pan)
    return dict(comparisons=comparison,limit='Primary top1 uses both orders per omitted primary name. allRank includes extra histories. Joint ordered uses global min over three support choices and global max over all negatives, including background, not an average. Directed near leakage counts any primary-name error, no deployment claim.'),out,rows
if __name__=='__main__':
    stage32(P32,protect32,SPEC32['gate']+' Each fold excludes its own gallery from queries. Extra histories evaluated only as omitted historical names. Joint ordered is global worst over 3 folds. Paired gain via family draws. Report any directed near leakage in the 3 primary folds by same vs different color.',[M32,F32],['p4532_transfer.py'])

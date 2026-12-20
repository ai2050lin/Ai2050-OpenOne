"""Before-expansion warnings use only the query's original sorted scores. No gold index."""
import p4524_base
from p4528_base import *
def roc28(f,y,p):
    # Orientation: lower predicted confidence for the positive = loss event.
    fam,ix=np.unique(f,return_inverse=True);weights=draw14(fam)
    a,b=np.flatnonzero(y),np.flatnonzero(~y)
    i,j=ix[a],ix[b]
    denom=(weights@np.bincount(i,minlength=len(fam)))*(weights@np.bincount(j,minlength=len(fam)))
    Z=[]
    for v in p:
        T=(v[a,None]<v[b])+0.5*(v[a,None]==v[b])
        H=np.zeros((len(fam),len(fam)));np.add.at(H,(i[:,None],j[None,:]),T)
        Z.append(((weights@H)*weights).sum(1)/np.where(denom>0,denom,1))
    return np.stack(Z,1)[denom>0]
def test28(q,log):
    D=panel28(D28);meta=meta28();rows=[];cases=[];checks={};arrays={}
    for k,(tag,idx,extra)in enumerate(cohorts28()):
        src=[D[tag+'_'+key]for key in ('gap','rel','top')];valid=D[tag+'_margin']>1e-7;fail=D[tag+'_new']<=1.e-7
        for length,scope in enumerate(('science','alternate','allOne','four')):
            if length<3:
                take=valid.copy()
                if length==0:take[:,1::2]=False
                if length==1:take[:,::2]=False
                a,b=np.where(take);Z=[x[a,b]for x in src];Y=fail[a,b]
            else:
                a=np.flatnonzero(valid.all(1));b=np.full(len(a),-1)
                Z=[x[a].min(1)for x in src];Y=fail[a].any(1)
            f=[meta[idx[t]]['family']for t in a]
            for h,(u,v)in enumerate(zip(a,b)):
                cases.append(dict(panel=tag,scope=scope,code=meta[idx[u]]['code'],view=v,loss=Y[h],
                  gap=Z[0][h],relative=Z[1][h],best=Z[2][h]))
            if not Y.any()or Y.all():continue
            roc=roc28(f,Y,Z)
            arrays[tag+'_'+scope]=roc
            for h,t in enumerate(('gap','relative','best')):
                x=Z[h];budget=int(np.ceil(len(x)/5))
                priority=x<=np.sort(x)[budget-1];tp=int((priority&Y).sum())
                row=dict(panel=tag,scope=scope,method=t,n=len(Y),positives=int(Y.sum()),families=len(set(f)),
                  failuresByFamily=len({v for v,s in zip(f,Y) if s}),alarms=int(priority.sum()),hits=tp,recall=float(tp/Y.sum()),
                  precision=float(tp/priority.sum()),medianLost=float(np.median(x[Y])),medianKept=float(np.median(x[~Y])),draws=len(roc)-1)
                ci21(row,'auc',roc[:,h]);ci21(row,'gain',roc[:,h]-roc[:,0])
                rows.append(row)
                if h==1 and length<2:
                    checks[tag+scope]=bool(row['positives']>=20 and row['families']>=10 and row['auc']>=.7 and row['aucLo']>.5 and row['gain']>=.05 and row['gainLo']>0)
        log(tag,k+1,2)
    archive20(P28,**arrays)
    return dict(passed=len(checks)==4 and all(checks.values()),gates=checks,
      limit='Condition on unique original match for scoring only. Predictor sees only sorted scores in its initial bank. AUC treats lost as positive; whole-family draws keep repeated queries together. Top fifth with full ties illustrative. Group four combines four queries, not deployable from a single name. Overlapping A and B are not independent.'),cases,rows
if __name__=='__main__':
    stage28(P28,test28,SPEC28['forecast'],[F28,D28])

"""Score frozen profiles, privileged controls and a scale-only transfer baseline."""
import p4524_base
from p4536_natural import *
S36=R36/'score'
DETAIL36=dict(primary=SPEC36['test'],extra='Calibrate carry by a scalar per direction least squares on development D with both orders and same genus weights. Unrestricted signs. Privileged other order. Keep averaged losses and paired family interval vs constant, letters, carry, output. Joint sign vs swapping both orders together. Gate all primary comparisons. C ranks compare each A-C and B-C pair in both orders. No select-on-answer.')
def quality36(X,A):
    D,H,R=cuts36(X);P,Q,S=cuts36(A)
    def right(a,b):return (sign36(a)*sign36(b)==1).all(2)
    own=right(D,P);swap=right(D,-P)
    both=right(R,S).all(-1);other=right(R,S[...,::-1]).all(-1)
    return dict(item=own,swap=swap,adv=own.astype(float)-swap,chance=(own.astype(float)+swap)/2,
       center=right(H,Q),sides=both,rank=both&own,swappedRank=other&swap,
       mae=abs(D-P).mean(-1),swapMAE=abs(D+P).mean(-1),mse=((D-P)**2).mean(-1),
       centerMAE=abs(H-Q).mean(-1),predTie=(sign36(P)==0).any(2))
def score36(q,log):
    m=panel28(M34);p=panel28(M36);a=panel28(F36);z=panel28(N36);y=panel28(E34)['Y']
    X=z['X'];D=z['D']
    i,g,f,agg,w,_=groups36(m,p,'development')
    u=D[i];v=u[:,::-1]
    scale=agg((u*v).mean(-1)).mean(0)/agg((v*v).mean(-1)).mean(0)
    need(np.allclose(a['carry'],y[:,::-1]),'carry')
    names=book(F36)['methods']+['scaled','otherOrder']
    scopes=[s for s in book(M36)['scopes']if s!='development']
    groups={s:groups36(m,p,s)for s in scopes}
    store={};cases=[];rows=[];metrics={}
    for h,key in enumerate(names):
        A=(X[:,:,::-1]if key=='otherOrder' else X[:,::-1]*scale[None,:,None,None] if key=='scaled' else x36(a[key],p))
        out=quality36(X,A)
        for s,(t,g,f,agg,w,_)in groups.items():
            store[s+'_'+key]=agg(np.stack([v[t] for v in out.values()],-1))
        if key=='pooled':
            for k in ['item','swap','rank','swappedRank']:store[k]=out[k]
        if h%4==0:log('predict',h+1,len(names))
    fields=list(out)
    for s,(t,g,f,agg,W,_)in groups.items():
        scores={}
        for key in names:
            val=store[s+'_'+key]
            boot=(W@val.reshape(len(g),-1)).reshape(len(W),2,-1)
            scores[key]={k:boot[:,:,j]for j,k in enumerate(fields)}
            for j,held in enumerate(['taxon','alias']):
                row=dict(scope=s,method=key,held=held,genera=len(g),families=len(set(f)))
                for k,v in scores[key].items():ci21(row,k,v[:,j])
                ci21(row,'gainZero',1-scores[key]['mae'][:,j]/np.maximum(1e-12,(W@store[s+'_constant'][:,j,fields.index('mae')])))
                ci21(row,'gainSwap',scores[key]['swapMAE'][:,j]-scores[key]['mae'][:,j])
                rows.append(row)
        for key in ['pooled','centered']:
            for ref in ['letters','output','carry','constant','scaled','centeredLetters','centeredOutput']:
                for j,held in enumerate(['taxon','alias']):
                    a0=scores[key];a1=scores[ref]
                    row=dict(scope=s,method=key,ref=ref,held=held)
                    for k in ['item','rank','center','sides']:
                        ci21(row,k,a0[k][:,j]-a1[k][:,j])
                    ci21(row,'gain',1-a0['mae'][:,j]/np.maximum(a1['mae'][:,j],1e-12))
                    row['mde']=float(2.8*np.std((a0['item']-a1['item'])[1:,j],ddof=1))
                    row['passed']=bool((ref=='constant'or(row['item']>=.05 and row['itemLo']>0))and row['gain']>=.05 and row['gainLo']>0)
                    cases.append(row)
        gate=[r for r in cases if r['scope']==s and r['method']=='pooled'and r['ref']in ['letters','output','carry','constant']]
        need(len(gate)==8,'primary');metrics[s]=sum(v['passed']for v in gate)
    archive20(S36,**store)
    return dict(scale=scale.tolist(),fields=fields,methods=names,rule=DETAIL36,passesOfEight=metrics,
      note='Cases.csv paired differences, gain=1-MAE/MAE_control. MDE rough 2.8 cluster bootstrap SE. Pairs.csv absolute metrics and relative gain vs zero plus absolute gain vs swap. Every sign test requires both orders.'),cases,rows
if __name__=='__main__':stage36(S36,score36,DETAIL36,[M36,F36,N36],['p4536_natural.py','p4536_forecast.py'])

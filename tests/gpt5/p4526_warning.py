"""Can we rank off-target responses before computing hs34? Four-layout maximum and withheld-name challenges."""
import p4524_base
from p4526_base import *
from p4526_trace import CUT26

def risk26(q,log):
    m,fields,z,y,f,sub=data26(q);tr,te=sub['development'],sub['held']
    a=np.load(T26/'local/panel.npz');G=np.load(F25/'local/panel.npz')
    M=a['answer'];k=a['name'];q0=G['product']
    selected=np.load(AUX23/'local/panel.npz')['ids']
    refs=[v for v in ref15()if v['screen']]
    targets=[refs[j]for j in selected];families=[r['family']for r in targets]
    for tag,raw in [('answer34',M[34]),('name12',k)]:need(abs(G[tag]-raw).max()<1.e-10,'aligned')
    freq=draw14(families);freq/=freq.sum(1,keepdims=True)
    # Each regression is independent for a given selector / name type / question order.
    pred={};pan={};fitted={}
    for cutoff in (27,33):
        ls=[l for l in CUT26 if 0<l<=cutoff]
        for name in ('direct','shift','ridge'):
            guess=np.empty_like(k[:,te])
            need(guess.shape==(64,len(te),2,2),'shape')
            coeff=[]
            for i in range(64):
                for b0 in range(2):
                    for o in range(2):
                        X=M[ls,i,:,b0,o].T
                        Y=M[34,i,tr,b0,o];mean=X[tr].mean(0)
                        if name=='direct':g=X[te,-1]
                        elif name=='shift':g=X[te,-1]+Y.mean()-mean[-1]
                        else:
                            F=X[tr]-mean;sd=np.maximum(np.linalg.norm(F,axis=0),1.e-12)
                            U=F/sd;beta=np.linalg.solve(U.T@U+.10*np.eye(len(sd)),U.T@(Y-Y.mean()))/sd
                            g=(X[te]-mean)@beta+Y.mean()
                            coeff.append(np.r_[beta,Y.mean()-mean@beta])
                        guess[i,:,b0,o]=g
            if coeff:fitted['fit'+str(cutoff)]=np.stack(coeff)
            pred[name+str(cutoff)]=guess*k[:,te]
    log('early signed regressions',1,4)
    names=[grams24(v['noun'])for v in fields[::2]]
    search=[grams24(v[key])for v in targets for key in ('taxon','common')]
    chars=binary24(search,names).reshape(64,2,len(y),2).max(1)[:,te]
    token=G['end'][:,te]
    rows=[];summary=[];passes={}
    for h,tag in enumerate(['all','scienceOnly','aliasOnly']):
        take=[0,1]if h==0 else [h-1];want=[0,1]if h==0 else [2-h]
        observed=abs(q0[:,te][:,:,want]).max((2,3))
        measures={name:abs(t[:,:,take]).max((2,3))for name,t in pred.items()}
        measures['name12']=abs(k[:,te][:,:,take]).max((2,3))
        # Lexical methods produce ranks only; raw values are not in product units.
        measures['spelling']=chars[:,:,take].max(2)
        measures['terminal']=(token[:,:,take]==2).any(2).astype(float)
        if h:measures['source34']=abs(q0[:,te][:,:,take]).max((2,3))
        pan[tag+'_actual']=observed
        expected=observed>.10;sel=np.arange(64);true=observed.argmax(1);peak=observed[sel,true]
        valid=(observed==peak[:,None]).sum(1)==1
        need(valid.all(),'unique actual maxima')
        for name,X in measures.items():
            pan[tag+'_'+name]=X
            rank=(X>=X[sel,true,None]).sum(1)
            row=dict(input=tag,method=name,targets=len(X),species=len(te),total=expected.size,bad=int(expected.sum()),
                top1=int((rank==1).sum()),top10=int((rank<=10).sum()),median=float(np.median(rank)),mae=None,lo=None,hi=None,
                gain=None,gainLo=None,gainHi=None,warn=None,miss=None,recall=None,precision=None,maxUnflagged=None)
            if name not in ('terminal','spelling','name12'):
                hit=X>.10
                mae=abs(observed-X).mean(1)
                row['mae'],row['lo'],row['hi']=ci17(freq@mae)
                if name[-2:] in ('27','33'):
                    baseline=measures['direct'+name[-2:]]
                    row['gain'],row['gainLo'],row['gainHi']=ci17(freq@(abs(observed-baseline).mean(1)-mae))
                row.update(warn=int(hit.sum()),miss=int((expected&~hit).sum()),
                    recall=float((hit&expected).sum()/expected.sum())if expected.any()else None,
                    precision=float((hit&expected).sum()/hit.sum())if hit.any()else None,maxUnflagged=float(np.where(~hit,observed,0).max()))
            summary.append(row)
            if name in ('ridge27','ridge33'):
                passes[tag+name]=bool(row['top10']>=.9*len(X)and (row['precision']or 0)>=.9 and (row['recall']or 0)>=.9 and row['gainLo']>0)
                for i,r in enumerate(targets):
                    j=true[i];v=m['a'][te[j]];est=X[i].argmax()
                    rows.append(dict(input=tag,method=name,target=r['taxon'],victim=v['taxon'],peak=peak[i],atPeak=X[i,j],rank=rank[i],
                        predicted=m['a'][te[est]]['taxon'],forecast=X[i,est],miss=int((expected[i]&~hit[i]).sum())))
        log(tag,2+h,4)
    archive20(W26,**pan,**fitted,test=te,targets=selected)
    return dict(gates=passes,primary=passes['allridge27'],limit='Conditional on the 428-victim bank, exact earlier observations of these questions. All uses the four pre-cut trajectories. Science-only predicts risk on alias, alias-only on scientific using the source peak unchanged. Family draws across fixed selectors for MAE only. Ties ranked pessimistically. External probes, not model edits.'),rows,summary

if __name__=='__main__':
    stage26(W26,risk26,'Use name12 and fixed answer34 weights on earlier answer states. Discovery: fit last-step offset or signed ridge of each selector and register/layout at cuts [5,12,20,27] or plus [30,33]. Center and L2-scale with 155 only, normalized penalty .10. Product with name12 then absolute max, not product of maxima. Same or withheld register. Lexical and key ranks only, thresholds only for product. Pessimistic ties.',[P26,T26],['p4526_trace.py'])

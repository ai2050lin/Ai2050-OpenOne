"""Other-family slopes on pre-opened P4516. Do not tune a threshold on the 14 known cases."""
from p4517_base import *
from p4516_transfer import estimate16
def bygen17(m,sel=None):
    group=defaultdict(list)
    for j in (range(len(m['a'])) if sel is None else sel):group[group16(m,j)].append(j)
    return [(k,np.array(x,dtype=int))for k,x in sorted(group.items())]
def ci17(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
def predict17(u,t,g):
    v=np.array([[np.mean(u[i]**2),np.mean(u[i]*t[i]),np.mean(t[i]**2)]for k,i in g])
    r,_,coef=estimate16(v,[k[0]for k,i in g]);p=np.zeros(len(u))
    for z,(k,i)in zip(coef,g):p[i]=z
    return r,p,v
def track17(q,log):
    m,z,full,base,alt,x=layout17();a=m['a'];y=m['y'];c,top,w=split17(q,m,z,full,base)
    lookup={v['j']:v for v in prompts17(m)}
    lengths=np.array([len(lookup[j]['spans']['N']) for j in full[:,0,1]])
    groups=bygen17(m)
    peer=np.array([min((k for k,t in enumerate(a) if j!=k and t['genus']==v['genus']),key=lambda k:(abs(int(lengths[j]-lengths[k])),a[k]['code']))for j,v in enumerate(a)])
    ix=full[:,:,[1,4]];final=zero16(z[:,:11].astype(float))
    actual=final[ix]-final[base]
    # Both directions together, the predictor sees only the independent other format's full-name state.
    diffs={}
    for key,site,l,h in [('embedding',0,0,1),('nameEarly',0,20,28),('nameLate',0,33,40),('endEarly',3,20,28),('endMid',3,28,33),('end35',3,33,36),('endLate',3,33,40)]:
        readout=zero16(x[l:h,:,site].mean(0,dtype=float))
        diffs[key]=(readout[ix[:,0]]-readout[base[:,0]])[:,::-1]
    diffs['wrongLate']=diffs['endLate'][peer]
    log('features',1,5)
    table=[];examples=[];stats={}
    nontriv=np.array([j for j,v in enumerate(a)if ' ' in v['common']])
    for test,t0,g,demean in [('scientific',actual[:,0],groups,False),('sameGenus',actual[:,0],groups,True),('common',actual[:,1],bygen17(m,nontriv),False),
        ('commonWithin',actual[:,1],[(k,i)for k,i in bygen17(m,nontriv) if len(i)>1],True)]:
        def transform(v):
            out=v.copy()
            if demean:
                for _,i in g:out[i]-=out[i].mean(0)
            return out
        scores={};t=transform(t0);event={}
        for name,v0 in diffs.items():
            u=transform(v0)
            p,beta,mom=predict17(u,t,g);scores[name]=p
            if test!='scientific':continue
            pred=final[base[:,0]]+beta[:,None,None]*u
            guess=pred.argmax(2)
            cases={}
            for typ,mask,call in [('rescue',np.isin(c,['rescue','fail','mixedWrong']),(guess==y[:,None]).all(1)),('reverse',np.isin(c,['reverse','retain','mixedRight']),(guess!=y[:,None]).all(1))]:
                positive=c==typ
                cases[typ]=[int(sum(mask&call&positive)),int(sum(mask&call)),int(sum(positive)),int(sum(mask))]
                if name in ('endEarly','endMid','end35','endLate'):
                    for j in np.flatnonzero(mask):
                        examples.append(dict(method=name,task=typ,taxon=a[j]['taxon'],family=a[j]['family'],genus=a[j]['genus'],truth=bool(positive[j]),
                             called=bool(call[j]),coeff=float(beta[j]),predicted=names16(guess[j]),actual=names16(w[full[j,0]])))
            event[name]=cases
        for name,r in scores.items():
            row=dict(test=test,method=name,n=sum(len(i) for k,i in g),genera=len(g),families=len({k[0] for k,i in g}))
            for k,v in [('R',r),('vsWrong',r-scores['wrongLate']),('vsEarly',r-scores['endEarly'])]:
                row[k],row[k+'Lo'],row[k+'Hi']=ci17(v)
            table.append(row)
        stats[test]=dict(events=event,passed=bool(all(v[0]>threshold and np.quantile(v[1:],.025)>0 for v,threshold in
           [(scores['endLate'],.1),(scores['endLate']-scores['wrongLate'],.05),(scores['endLate']-scores['endEarly'],.05)])))
        log(test,1+len(stats),5)
    return stats,examples,table
if __name__=='__main__':stage17(X17,track17,dict(
    question='No balanced causal contrast in the 14 extremes. Predict continuous scientific full-minus-genus and common full-minus-last score changes in NP from PN and reverse. Common restricted to multiple words. Also subtract each within-genus mean on the same roster on each side (diagnostic, not a single isolated input). Common target never a model input. No other full answer or target label in slope or vector.',
    method='11 centered logits, one nonnegative gain fitted on other families by average per-genus loss including both directions, equal form weights. Use name-end lens hs0,20..27,33..39 and answer-end 20..27,28..32,33..35,33..39. Matched wrong uses nearest token-length congener with USDA tie-break, no outcomes or references used. Refit family bootstrap 4000. Require late R>.10 lower>0, gain over wrong and early >.05 lower>0. Already exposed. No causal conclusion.',
    events='Only for stable bare genus cases. Add predicted increment to observed bare genus logits and select argmax of 11. Evaluate if both predictions correct vs all five original full-vocabulary answers correct on 181, or both wrong vs all five valid wrong on 191. Reference used in evaluation only. Count TP, calls, positives, N. >=20 positive genera, 10 families plus precision/recall >=.60 required for use. No threshold tuning. CPU <=900s.'),[A17],['p4516_transfer.py'])

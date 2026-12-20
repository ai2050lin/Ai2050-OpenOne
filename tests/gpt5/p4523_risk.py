"""Predict responses of frozen dual external selectors before seeing new probe prompts."""
from p4523_base import *
from scipy.stats import rankdata

def data23(q):
    items,qs,rows,ref,ids,z=stack21(q)
    m,_,f,p,h,tr,te=data21()
    pos={v['code']:i for i,v in enumerate(items)}
    lookup=np.array([pos[v['code']] for v in m['a']])
    extra=sorted(set(range(len(items)))-set(ids)-set(lookup))
    need(len(extra)==1375 and len(ids)==64 and len(lookup)==616,'disjoint')
    need(not set(m['a'][i]['family']for i in tr)&set(m['a'][j]['family']for j in te),'families')
    panel=np.load(K21/'local/panel.npz')
    need(np.array_equal(panel['test'],te),'external')
    for j in range(616):
        need(items[lookup[j]]['taxon']==m['a'][j]['taxon'] and items[lookup[j]]['common']==m['a'][j]['common'],'name')
    return items,qs,rows,ids,z,m,f,tr,te,lookup,extra,panel

def old23(qs,l):
    raw=po.load15(qs,l).reshape(-1,2,2,4,5120)
    return unit23(B17(raw[:,:,:,3]).astype(float))

def probe23(W,X):
    return (W@X.reshape(-1,5120).T).reshape(len(W),*X.shape[:-1])

def risk23(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,panel=data23(q)
    cases=[];summary=[];arrays={};result={}
    families=np.array([items[j]['family']for j in ids])
    G=draw14(families);G/=G.sum(1,keepdims=True)
    for it,l in enumerate((34,27)):
        tag=str(l)+'_dual';W=panel[tag+'Weights'];old=old23(qs,l)
        oldScores=probe23(W,old[lookup]);A=oldScores[:,tr]
        T=unit23(B17(join16(m,l)[f[tr][:,:,[2,3,4]],3]).transpose(0,2,1,3).astype(float))
        F=probe23(W,T)
        # Use discovery-only displacements. One value per name, target prompt and selector.
        avg=A.mean(2,keepdims=True)
        shift=(F-avg).mean(1,keepdims=True)
        X=oldScores[:,te];P=X.mean(2,keepdims=True)
        centered=avg-avg.mean(1,keepdims=True)
        slope=(centered*(F-F.mean(1,keepdims=True))).sum(1,keepdims=True)/np.maximum((centered**2).sum(1,keepdims=True),1e-14)
        preds={'oldMax':np.abs(X).max((2,3)),
               'oldMean':np.abs(P).max((2,3)),
               'shift':np.abs(P+shift).max((2,3)),
               'calibrated':np.abs((P-avg.mean(1,keepdims=True))*slope+F.mean(1,keepdims=True)).max((2,3))}
        arrays[tag+'_prediction']=np.stack(list(preds.values()),-1)
        arrays[tag+'_shift']=shift
        log('predictions fixed hs'+str(l),2*it+1,4)
        Y=np.abs(panel[tag][:,64:]).max((2,3));arrays[tag+'_observed']=Y
        real=Y.argmax(1);each=np.arange(len(W));peak=Y[each,real]
        base=preds['oldMax']
        truth=Y>.1
        # Ranking, victim identity, regret and false negatives all based on the same 453 species.
        for method,forecast in preds.items():
            ranks=rankdata(-forecast,axis=1,method='average')
            picked=forecast.argmax(1)
            rank=ranks[each,real]
            hit=forecast>.1
            e=np.abs(Y-forecast).mean(1)
            delta=np.abs(Y-base).mean(1)-e
            alert=(truth&hit).sum(1)/np.maximum(1,truth.sum(1))
            prec=(truth&hit).sum(1)/np.maximum(1,hit.sum(1))
            gap=peak-Y[each,picked];missed=np.where(~hit,Y,0).max(1)
            row=dict(layer=l,method=method,n=len(real),top1=int((rank==1).sum()),top10=int((rank<=10).sum()),medianRank=float(np.median(rank)),
                actualBad=int(truth.sum()),flagged=int(hit.sum()),hidden=int((truth&~hit).sum()),eligible=int(Y.size),
                meanPeak=float(peak.mean()),peakError=float(abs(peak-forecast.max(1)).mean()),worstUnflagged=float(missed.max()))
            for k,v in [('regret',gap),('mae',e),('improvement',delta),('top10Rate',rank<=10),('recall',alert),('precision',prec)]:ci21(row,k,G@v)
            summary.append(row)
            for b,j in enumerate(ids):
                cases.append(dict(layer=l,method=method,target=items[j]['taxon'],family=families[b],actual=m['a'][te[real[b]]]['taxon'],
                    predicted=m['a'][te[picked[b]]]['taxon'],rank=rank[b],observedPeak=peak[b],predictedPeak=forecast[b,picked[b]],atActual=forecast[b,real[b]],
                    actualAtPick=Y[b,picked[b]],missed=int((truth[b]&~hit[b]).sum()),regret=gap[b],mae=e[b]))
        result[str(l)]=dict(targetFamilies=len(set(families)),victimFamilies=len({m['a'][te[j]]['family']for j in real}),uniqueVictims=len(set(real.tolist())),
            layers='hs27 companion control'if l==27 else 'hs34 primary',gate=bool(summary[-2]['improvementLo']>0 and summary[-2]['top10']>summary[-4]['top10']))
        log('evaluated hs'+str(l),2*it+2,4)
    archive20(R23,**arrays,selectors=ids,background=te)
    return dict(result=result,methods=list(preds),limit='Predict external readout risk only, not original-model errors. Intervals resample selector families conditionally on a fixed 453-species panel, not all possible victims. Prior examples exposed. 64 selectors share a fitted basis.'),cases,summary

if __name__=='__main__':
    stage23(R23,risk23,'The two old frames for each name predict max |probe| over the 3 remaining frames and both names. Compare max and mean, discovery-only mean shift (primary), affine calibration (secondary). Require lower cluster interval of MAE improvement >0 and more top10 hits than old max. Do not use frame labels to choose an edit. The risk model is an external audit only.',[D23])

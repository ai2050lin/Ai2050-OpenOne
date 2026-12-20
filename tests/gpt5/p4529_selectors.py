"""Cross-name selectors for ALL 164 identities. Acquisition on current scientific/common, challenge on every historical record."""
import p4524_base
from p4529_base import *
S29=R29/'selectors'
def select29(q,log):
    rows,m=samples29();a=layout16();r,t,_,get=bank27(q)
    K=np.arange(164);w=m['who'][:164];n=len(rows)
    invmap={j:i for i,j in enumerate(w)};who=np.array([invmap[i]for i in m['who']]);J=np.arange(n)
    need(len(w)==len(set(w))==164 and np.array_equal(who[:164],K),'owners')
    names=np.array([v['historical']for v in rows])
    used={x[k]for i in w for x in [r['a'][i]]for k in ('taxon','alias')}
    need(not (set(names)&used),'labels overlap')
    targets=np.vstack([np.repeat(np.eye(len(w)),4,0),np.zeros((155*4,len(w)))])
    truth=m['gold'][:164];sense=np.array([v['genus'] for v in rows])
    close=(sense[:164,None]==sense[None,:])&np.array([[x['family']==v['family'] for v in rows] for x in rows[:164]])
    same=truth[:,None]==m['gold'][None,:];identity=K[:,None]==who[None,:]
    outside=np.setdiff1d(np.arange(1776),w)
    outcolor=np.array([inv.HUES.index(r['a'][j]['color'])for j in outside])
    paths={};bank={};data=dict(owner=who,same=same,close=close,outside=outside)
    err=0.
    def native(l,p):return unit23(B17(slice26(a,m['slots'][:,1].reshape(-1),l)[:,p]).reshape(n,2,-1).astype(float))
    for k,(tag,l,p)in enumerate([('name12',12,0),('answer34',34,3)]):
        states=unit23(get(l,p))
        X=np.concatenate([states[w],unit23(state27(t,l,p))]).reshape(-1,5120)
        weights,error=fit_address23(X,targets);err=max(error,err)
        data[tag+'_W']=weights
        paths[tag]=np.einsum('sd,iod->sio',weights,native(l,p),optimize=True)
        bank[tag]=(weights@states[outside].reshape(-1,5120).T).reshape(len(w),len(outside),4)
        if tag=='answer34':
            for ell in (27,33):
                pred=np.einsum('sd,iod->sio',weights,native(ell,p),optimize=True)
                data['through'+str(ell)]=pred*paths['name12']
        log('solve '+tag,k+1,6)
    paths['product']=paths['name12']*paths['answer34'];bank['product']=bank['name12']*bank['answer34']
    rowsout=[];cases=[];summary={};eligible={}
    for k,key in enumerate(paths):
        V=paths[key];A=abs(V).max(2);cross=np.abs(bank[key]).max(2)
        own=V[who,J].min(1);outsidePeak=cross.max(1)
        real=np.where(~identity,A,0.)
        # Challenge every learned selector against all aliases of each non-target.
        peak=real.max(1);historicalOwner=np.array([own[who==s].min() for s in K])
        effective=np.minimum(own[:164],historicalOwner)
        hard=(effective>=.5)&(np.maximum(peak,outsidePeak)<=.1)
        easy=(own[:164]>=.5)&(real[:,:164].max(1)<=.1)
        exposed=V.copy();exposed[who,J]=-np.inf
        wins=(V[who,J]>(exposed.max(0)+1.e-7)).all(1)
        selected=V[who,J].min(1)>=.5
        data[key]=V;data[key+'_bank']=cross;data[key+'_pass']=hard
        summary[key]=dict(primaryWins=int(wins[:164].sum()),extraWins=int(wins[164:].sum()),
           primaryOn=int(selected[:164].sum()),allOn=int((effective>=.5).sum()),medianOwn=float(np.median(own[:164])),
           primarySafe=int((real[:,:164].max(1)<=.1).sum()),primaryPass=int(easy.sum()),
           allAliasesSafe=int((peak<=.1).sum()),outsideSafe=int((outsidePeak<=.1).sum()),allPass=int(hard.sum()),
           sixPass=int((hard&m['six'][:164]).sum()),outsideAlerts=int((cross>.10).sum()),
           outsideSameAlerts=int(((cross>.10)&(truth[:,None]==outcolor[None,:])).sum()))
        for s in K:
            j=int(np.argmax(real[s]));z=int(np.argmax(cross[s]))
            cases.append(dict(method=key,code=rows[s]['code'],current=rows[s]['taxon'],historical=rows[s]['historical'],gold=rows[s]['color'],
                allSix=m['six'][s],minPrimary=own[s],minAll=effective[s],primaryWinner=wins[s],
                maxAlias=peak[s],via=rows[j]['historical'],sameColor=same[s,j],sameGenus=close[s,j],
                maxOutside=outsidePeak[s],viaOutside=r['a'][outside[z]]['taxon'],passAll=hard[s]))
        checks={key:A}
        if key=='product':checks.update({k0:abs(data[k0]).max(-1)for k0 in ['through27','through33']})
        for pop,mask in groups29(m).items():
            for label,sub in dict(all=~identity,congeneric=close,same=same,nearSame=same&close,nearDiff=~same&close).items():
                use=(~identity)&sub&mask[None,:];positive=use&(A>.10);y=int(positive.sum())
                rr=report29(rows,positive.any(0))
                for method,z in checks.items():
                    alerts=use&(z>.10);hit=int((alerts&positive).sum());nobs=int(use.sum())
                    result=dict(truth=key,forecast=method,pool=label,scope=pop,n=nobs,actual=y,alerts=int(alerts.sum()),hits=hit,
                       recall=hit/max(y,1),precision=hit/max(int(alerts.sum()),1),owners=int(positive.any(1).sum()),
                       affected=rr['species'],affectedGenera=rr['genera'],affectedFamilies=rr['families'])
                    rowsout.append(result)
                    if key=='product' and method=='through33' and pop=='primary':
                        eligible[label]=bool(y>=20 and rr['families']>=10 and rr['genera']>=20 and hit>=.9*y and alerts.sum()<=.05*nobs)
        log(key,k+3,6)
    archive20(S29,**data);log('save',6,6)
    return dict(results=summary,fitError=err,supportAndRecall=eligible,limit='External minimum-norm readouts only, current and common names supervised (four forms). No historical positive training. All aliases + 1612 other species in roster, not all possible names. Scores are not probabilities or real edit outcomes. Early endpoint projections predict only product response.'),cases,rowsout
if __name__=='__main__':
    stage29(S29,select29,'After finding zero same-genus opportunities for old 64 guards, transplant P4523 fixed QR algorithm, positions, product, threshold >=.50 and abs off-target <=.10. Make 164 selectors, all 4 current/common forms of every owner, negatives other owners plus 155 development x4. No historic forms fitted. Evaluate 242 historic names and 1612 unrelated catalog rows including same-genus/colour subsets. Both orders, strict min and max. Direct transfer of the answer projection to earlier layers 27,33 before answer34, fixed name12. At least 20 alert events, 20 genera and 10 families, recall >=.90 at <=.05 warnings. Descriptive only.',[M29,W29],['p4523_address.py'])

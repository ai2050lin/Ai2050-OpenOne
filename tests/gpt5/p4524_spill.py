"""Rechallenge the 64 frozen probes. Include all unselected aliases as possible collateral targets."""
from p4524_extension import *
S24=R24/'interference'

def spill24(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok=prefix24(q)
    refs,probe,owner=selections24()
    need(book(G24)['scopePass'],'format')
    B=np.load(AUX23/'local/panel.npz');S=np.load(A23/'local/panel.npz')
    ii,jj=S['pairs'].T;stable=S['stable']
    n=len(ids);rank={u:i for i,u in enumerate(owner)}
    prior=read(ROOT23/'audit.json')['extended']
    check={};cases=[];summary=[];pan={}
    for j,(label,l,pos)in enumerate([('name12',12,0),('answer34',34,3)]):
        W=B[label+'_W'];fn='hs%d.npy'%l
        H=join16(m,l)
        Z=unit23(B17(H[f[tr][:,:,[2,3,4]],pos]).astype(float))
        check[label]=probe23(W,Z).reshape(n,len(tr),6)
        Y=unit23(B17(np.load(D24/fn)[:,pos]).astype(float).reshape(len(refs),2,5120))
        pan[label]=probe23(W,Y)
        log(label,j+1,3)
    for store in (check,pan):store['product']=store['name12']*store['answer34']
    for label in list(pan):
        V=pan[label];oldLeak=np.maximum(B[label+'_other'],np.abs(check[label]).max((1,2)))
        oldMin=B[label+'_target'];eligible=(oldMin>=.5)&(oldLeak<=.1)
        need({items[ids[i]]['taxon'] for i in np.flatnonzero(eligible)}==set(prior[label]['names']),'prior')
        hit=owner[None,:]==np.asarray(ids)[:,None]
        worst=np.where(hit,-1.,np.abs(V).max(2));peaks=worst.max(1);who=worst.argmax(1)
        seen=hit.any(1)
        newMin=np.where(hit,V.min(2),np.inf).min(1)
        total=np.maximum(oldLeak,peaks);target=np.minimum(oldMin,newMin)
        ok=(target>=.5)&(total<=.1)
        for i,u in enumerate(ids):
            ix=rank.get(u);k=who[i];info=refs[k]
            cases.append(dict(method=label,taxon=items[u]['taxon'],common=items[u]['common'],family=items[u]['family'],
                synonym=refs[ix]['synonym']if ix is not None else '',oldMin=oldMin[i],oldLeak=oldLeak[i],prior=bool(eligible[i]),
                NP=V[i,ix,0]if ix is not None else '',PN=V[i,ix,1]if ix is not None else '',newForeignMax=peaks[i],
                offender=info['synonym'],otherSpecies=info['taxon'],totalMax=total[i],availablePass=bool(ok[i]),
                worstName=float(pan['name12'][i,k,np.abs(V[i,k]).argmax()]),worstAnswer=float(pan['answer34'][i,k,np.abs(V[i,k]).argmax()])))
        both=seen[ii]&seen[jj]&stable
        summary.append(dict(method=label,knownOnly=int(eligible.sum()),eligibleWithAlias=int((eligible&seen).sum()),
            withAlias=int(seen.sum()),ownAliasAboveHalf=int(((newMin>=.5)&seen).sum()),surviveForeign=int((eligible&(total<=.1)).sum()),
            surviveAllAvailable=int(ok.sum()),withAliasPass=int((seen&ok).sum()),eligiblePairs=int(both.sum()),bothAliasPass=int((both&ok[ii]&ok[jj]).sum()),
            tested64=int((ok[ii]&ok[jj]&stable).sum()),exceedsOldWorst=int((peaks>oldLeak).sum())))
    # Per-query enrichment of the multiplicative failure, not a product of maxima.
    vals=abs(pan['product']).max(2)
    strata=[];family=np.array([items[i]['family'] for i in ids])
    for label,indices in [('old4',extra),('new2',owner)]:
        if label=='old4':
            V=[]
            for tag,l,pos in [('name12',12,0),('answer34',34,3)]:
                X=unit23(old_pos24(qs,l,pos)[extra]);V.append(probe23(B[tag+'_W'],X))
            vals=np.abs(V[0]*V[1]).max((2,3))
            lists=[[seq24(qs[4*u+k]) for k in (0,1)] for u in extra]
        else:
            vals=np.abs(pan['product']).max(2);lists=[[seq24(v)]for v in probe[::2]]
        need(vals.shape==(n,len(indices)),'species by selector')
        tags=np.zeros(vals.shape,dtype=int)
        for i,t in enumerate(ids):
            own=[seq24(qs[4*t+k])for k in (0,1)]
            end={v[-1]for v in own};tokens=set(own[0]+own[1])
            for h,words in enumerate(lists):
                if indices[h]==t:tags[i,h]=-1
                elif any(v[-1]in end for v in words):tags[i,h]=2
                elif any(tokens&set(v)for v in words):tags[i,h]=1
        pan[label+'_tags']=tags;pan[label+'_peak']=vals
        for t,word in enumerate(['none','sharedNotLast','sharedLast']):
            use=tags==t;support=use.any(1)
            rate=((vals>.1)&use).sum(1)[support]/use.sum(1)[support]
            top=np.where(tags>=0,vals,-1).argmax(1)
            strata.append(dict(panel=label,group=word,probes=int(support.sum()),cells=int(use.sum()),
                 peakCount=int((tags[np.arange(n),top]==t).sum()),violations=int(((vals>.1)&use).sum()),
                 average=float(vals[use].mean())if use.any()else None,rates=confidence24(rate,family[support])))
    archive20(S24,**pan,ids=ids,owner=owner)
    log('protection',3,3)
    return dict(strata=strata,limits='Primary pre-frozen probes on two new names layouts. Old 1375 are diagnostic. sharedLast is any of two names versus any other relevant name. Groups are properties of species pairs, not a causal intervention. A missing new target alias does not count as a successful alias test.'),cases,summary
if __name__=='__main__':
    stage24(S24,spill24,'Apply every P4523 readout to all 960 without filtering. Check the 5 previous positives and the other 59, separate held own aliases and new false positives. Recovery of old controls incl 163 previous training backgrounds. Diagnostic endpoint and token strata on 1375 old negatives and all new aliases, threshold unchanged.',[G24,E24],['p4524_identity.py','p4524_extension.py'])

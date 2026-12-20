"""Fixed cross-name response and absolute protection tests. No editing or model-visible target IDs."""
from p4519_combine import *
P19=BASE19/'guard'
def guard19(q,log):
    m,p,h,tr,te=addresses19()
    W=np.load(C19/'local/panel.npz');meta=readcsv16(I18)
    ij=np.load(I18/'local/panel.npz')['ij'][W['pairIndex']]
    ref={j:i for i,j in enumerate(te)}
    u,v=np.vectorize(ref.__getitem__)(ij).T
    masks={tag:np.array([tag=='all'or meta[i][tag]=='True'for i in W['pairIndex']])for tag in ['all','stable','strict']}
    mask=np.load(A19/'local/panel.npz')['mask'][:,1]
    V=B17(np.load(D19/'gqa.npz')['v']).astype(float)
    x=(np.einsum('ij,ijk->ik',mask,V)/mask.sum(1,keepdims=True))[h]
    for root in [DG,OD,RD,D16]:files15(root,['hs27.npy'])
    early=raw17(m,np.array([r['j']for r in p]),27)[h].astype(float)
    heads=act18(29)[0][h][:,:,:,[14,10]].reshape(*h.shape,-1).astype(float)
    def normalize(x):
        a=x-x[tr].mean(0)
        return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-20)
    e,t,h0=map(normalize,[early,x,heads])
    features=dict(earlyMean=np.concatenate([e,t],-1)/np.sqrt(2),heads=h0,hs27=e,equal=t)
    def response(X,ids):
        # One academic name in one layout. Every probe is scored with the same key.
        a=X[ids];query=a[:,0]
        val=(query.reshape(-1,a.shape[-1])@a.reshape(-1,a.shape[-1]).T).reshape(len(ids),2,len(ids),2,2)
        pos=np.arange(len(ids))
        true=val[pos,:,pos].min((1,2,3))
        val[pos,:,pos]=-np.inf
        rival=val.max((1,2,3,4))
        neg=np.where(np.isfinite(val),np.abs(val),0).max((1,2,3,4))
        return true,rival,neg,val
    summary=[];rows=[];panels={}
    for i,(tag,X)in enumerate(features.items()):
        own,rival,absR,sim=response(X,te)
        train,noise,_,_=response(X,tr)
        # Fixed cutoff just above largest false match over all discovery keys. No evaluation tuning.
        cut=float(np.nextafter(noise.max(),np.inf))
        member=(own>=cut)&(rival<cut)
        possible=own>rival
        strict=(own>=.5)&(absR<=.1)
        ab=sim[u,:,v];ba=sim[v,:,u]
        leak=np.maximum(np.abs(ab).max((1,2,3)),np.abs(ba).max((1,2,3)))
        strength=np.minimum(own[u],own[v])
        pairGate=(strength>=.5)&(leak<=.1)
        joint=possible[u]&possible[v]
        panels[tag]=np.stack([ab,ba],1)
        for j,k in enumerate(W['pairIndex']):
            row=meta[k]
            rows.append(dict(method=tag,A=row['A'],B=row['B'],genus=row['genus'],family=row['family'],color=row['color'],
                stable=row['stable'],strict=row['strict'],bothIdentified=bool(W['joint'][j,4]),minA=own[u[j]],minB=own[v[j]],
                peerMax=leak[j],pairGate=bool(pairGate[j]),maxDistractorA=rival[u[j]],maxDistractorB=rival[v[j]],
                marginA=own[u[j]]-rival[u[j]],marginB=own[v[j]]-rival[v[j]],bothSeparable=bool(joint[j]),
                calibrated=bool(member[u[j]]and member[v[j]])))
        for group,pick in masks.items():
            rank=pick&W['joint'][:,4]
            summary.append(dict(method=tag,group=group,n=int(pick.sum()),earlyMeanRanked=int(rank.sum()),
                rankGenera=len({meta[k]['genus']for j,k in enumerate(W['pairIndex'])if rank[j]}),
                rankFamilies=len({meta[k]['family']for j,k in enumerate(W['pairIndex'])if rank[j]}),
                passPair=int((pick&pairGate).sum()),passAll=int((pick&strict[u]&strict[v]).sum()),
                separable=int((pick&joint).sum()),calibrated=int((pick&member[u]&member[v]).sum()),
                poolSize=len(te),speciesProtect=int(strict.sum()),speciesSeparable=int(possible.sum()),
                cutoff=cut,devHits=int((train>=cut).sum()),speciesCalibrated=int(member.sum()),
                falseTargets=int((rival>=cut).sum())))
        log(tag,i+1,4)
    archive19(P19,ij=ij,**panels)
    return dict(primary=[r for r in summary if r['method']=='earlyMean'],
        limit='Single scientific key per layout, both layouts must work. Per-system normalization uses source/target register and layout, so even a pass is not an internal address. Self includes 2 names by 2 layouts. Absolute fixed local score gate separate from an optimistic per-species cutoff and an exploratory frozen discovery cutoff. No colors or genus for scoring. Hypothetical only.'),rows,summary
if __name__=='__main__':
    stage19(P19,guard19,dict(common=SPEC19,posthoc='Check combined cosine versus each component and native pair. Same frozen feature protocol. One scientific name per query; require both query layouts separately to rank both names in both layouts above ALL other names of 452 species. Test fixed .5 and abs .1 local overlap on pair and all, any per-species cutoff diagnostic, and one cutoff above max discovery impostor for each representation across 163 species. No cohort gains from paired duplication. Counts not editing outcomes.'),[C19,A19],['p4519_readers.py','p4519_attention.py','p4519_lookup.py','p4519_combine.py'])

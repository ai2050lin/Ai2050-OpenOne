"""Post-hoc concentration and partner dependence of all exact hits. Scores only."""
import p4524_base
from p4538_pairs import *
A38=R38/'anchor'
NOTE38=dict(scope='Observed all 5 primary hits sharing one endpoint. Post hoc diagnostic only, no threshold, no selection of an improved method. For ALL eligible pairs omit both endpoint species from a genus mean profile. Replace either one with that profile. Keep the original answers for scoring. Also substitute every third species in each exact hit, retaining both original color requirements. Counts are dependent. Changes are in an external rule, not a model intervention.')
def anchor38(q,log):
    m,a,y,g,gi,f=trials38();i,j=a.T;Y=fields38()['contrast'];z=m['gold'];names=m['names']
    gen=m['gen'];gs,idx,n=np.unique(gen,return_inverse=True,return_counts=True)
    total=np.zeros((len(gs),*Y.shape[1:]))
    np.add.at(total,idx,Y)
    N=n[idx[i]]-2;ok=N>0
    need(not m['dev'][np.isin(gen,g)].any(),'donor split')
    mu=(total[idx[i]]-Y[i]-Y[j])/np.maximum(1,N)[:,None,None,None]
    A=pred38(Y[i],Y[j]);L=pred38(Y[i],mu);R=pred38(mu,Y[j])
    L[~ok]=-1;R[~ok]=-1
    hit=lambda v:(v==y[:,None,None,:]).all((1,2,3))
    orig,left,right=map(hit,(A,L,R))
    hub=int(np.bincount(a[orig].ravel()).argmax());ex=(a==hub).any(1)
    need(np.array_equal(A,panel28(P38)['contrast']) and orig.sum()==5 and ex[orig].all(),'membership')
    rows=[];cases=[]
    for key,mask in [('all',ok),('withoutHub',ok&~ex),('withHub',ok&ex),('genusBlueRed',ok&(gen[i]==gen[hub])&(np.sort(y,axis=1)==[1,8]).all(1)),('hits',ok&orig)]:
        rows.append(dict(scope=key,n=int(mask.sum()),genera=len(np.unique(gi[mask])),real=int(orig[mask].sum()),
            keepI=int(left[mask].sum()),keepJ=int(right[mask].sum()),either=int((left|right)[mask].sum()),
            both=int((left&right)[mask].sum()),realAndEither=int((orig&(left|right))[mask].sum())))
    for k in np.flatnonzero(orig):
        others=np.flatnonzero(gen==gen[i[k]])
        donors=others[~np.isin(others,a[k])]
        need(np.allclose(Y[donors].mean(0),mu[k]),'mean')
        for side in [0,1]:
            fixed,replaced=a[k,side],a[k,1-side]
            trial=pred38(Y[fixed],Y[donors])
            targets=z[[fixed,replaced]]
            changed=(trial==targets).all((1,2,3));same=z[donors]==z[replaced];opp=z[donors]==z[fixed]
            cases.append(dict(index=k,keep=names[fixed,0],replaced=names[replaced,0],keepId=fixed,omitId=replaced,
                meanHit=bool([left,right][side][k]),donors=len(donors),hits=changed.sum(),same=same.sum(),sameHit=(same&changed).sum(),
                opposite=opp.sum(),oppHit=(opp&changed).sum(),third=(~(same|opp)).sum(),thirdHit=(changed&~(same|opp)).sum(),
                successIds=' '.join(map(str,donors[changed]))))
    archive20(A38,mean=mu,n=N,keepI=L,keepJ=R,hit=orig)
    log('donors',1,1)
    return dict(detail=NOTE38,hub=hub,hubName=names[hub].tolist(),primaryNoHub=int((~ex).sum()),hitsNoHub=int(orig[~ex].sum()),
        genusSize=int(n[idx[hub]]),noDonor=int((~ok).sum()),hubPairs=int(ex.sum()),hubBlue=int((ex&(y==1).any(1)).sum())),cases,rows
if __name__=='__main__':stage38(A38,anchor38,NOTE38,[P38],['p4538_pairs.py'])

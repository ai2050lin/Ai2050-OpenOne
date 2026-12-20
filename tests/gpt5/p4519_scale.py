"""Diagnostic upper bounds for score scales, never used as a target selector."""
from p4519_guard import *
U19=BASE19/'scale'
def scale19(q,log):
    m,p,h,tr,te=addresses19()
    M=np.load(A19/'local/panel.npz')['mask'][:,1]
    val=B17(np.load(D19/'gqa.npz')['v']).astype(float)
    V=(np.einsum('ij,ijk->ik',M,val)/M.sum(1,keepdims=True))[h]
    for root in [DG,OD,RD,D16]:files15(root,['hs27.npy'])
    E=raw17(m,np.array([x['j']for x in p]),27)[h].astype(float)
    def unit(a):
        x=a[te]-a[tr].mean(0)
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    def scores(a):
        x=unit(a)
        return np.einsum('ajk,blmk->ajblm',x[:,0],x,optimize=True)
    target=np.arange(len(te));rows=[];summary=[]
    W=np.load(C19/'local/panel.npz')
    ij=np.load(P19/'local/panel.npz')['ij']
    a,b=np.vectorize({j:i for i,j in enumerate(te)}.__getitem__)(ij).T
    meta=readcsv16(I18)
    masks={k:np.array([k=='all'or meta[j][k]=='True'for j in W['pairIndex']])for k in ['all','stable','strict']}
    sim=.5*(scores(E)+scores(V))
    true=sim[target,:,target].copy()
    sim[target,:,target]=-np.inf
    alt=sim.max(2)
    allPos=true.min((1,2,3));allNeg=alt.max((1,2,3))
    need((allPos<=allNeg).all(),'joint score check')
    for side,tag in enumerate(['same','cross']):
        own=true[:,:,side];wrong=alt[:,:,side]
        first=own.min((1,2));last=wrong.max((1,2))
        pooled=first>last
        if side==0:both=pooled
        else:both=both&pooled
        for j,i in enumerate(te):
            v=m['a'][i]
            t=wrong[j].argmax();d,e=divmod(int(t),2)
            distractor=m['a'][te[sim[j,d,:,side,e].argmax()]]
            rows.append(dict(taxon=v['taxon'],reg=tag,ownMin=first[j],wrongMax=last[j],gap=first[j]-last[j],
                bestImpostor=distractor['taxon'],sameGenus=distractor['genus']==v['genus'],possible=bool(pooled[j]),
                perCell=bool((own[j]>wrong[j]).all()),oppositePrompt=bool((own[j,0,1]>wrong[j,0,1])and(own[j,1,0]>wrong[j,1,0]))))
        for name,pick in masks.items():
            summary.append(dict(reg=tag,group=name,n=int(pick.sum()),possible=int(pooled.sum()),pairs=int((pick&pooled[a]&pooled[b]).sum()),
              medianOwn=float(np.median(first)),medianWrong=float(np.median(last)),perCell=int((own>wrong).all((1,2)).sum()),
              oppositePrompt=int(((own[:,0,1]>wrong[:,0,1])&(own[:,1,0]>wrong[:,1,0])).sum())))
    log('separate',1,1)
    return dict(individualBoth=int(both.sum()),individualPerCell=int((true>alt).all((1,2,3)).sum()),pairs={k:int((v&both[a]&both[b]).sum())for k,v in masks.items()},
        caveat='Oracle comparison of weakest true score and strongest impostor, per species and name system, no fitted selector. Upper bound on positive threshold separability only.'),rows,summary
if __name__=='__main__':
    stage19(U19,scale19,dict(common=SPEC19,posthoc='Diagnostic only after failed joint score. Separate same and cross-name candidates with one threshold per species per register, or compare each source and target format cell. Show upper bounds using labels, never choose targets from question ID or position.'),[P19,C19,A19],['p4519_readers.py','p4519_attention.py','p4519_lookup.py','p4519_combine.py','p4519_guard.py'])

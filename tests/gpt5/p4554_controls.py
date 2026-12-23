"""P4554 alias CPU retry. Keep the output folder separate from the observed margin array."""
from p4554_alias import *
def run(folder,store):
    keep,bank=select54();g=groups54(bank)
    hard=np.load(SRC53/'relative/local/matrices.npz')['fourMask'][keep]
    names=load54('rank','patterns')
    prior=names['rank'];two=names['passed']
    a=load54('isolated');temp=a['gram']
    levels=['name'+str(i)for i in LEVELS]+['diffColor'+str(i)for i in [12,20,28]]
    grams=np.concatenate([inputGram(),temp[[POINTS.index(i)for i in [12,20,28]],1,1]])
    n=len(keep);cases=[];summary=[]
    rank=np.zeros((len(levels),n,n));allok=np.zeros_like(rank)
    start=0
    for ix in g:
        w=len(ix)*6
        matrix=grams[:,start:start+w*w].reshape(len(levels),w,w);start+=w*w
        for j,(level,r)in enumerate(zip(levels,matrix)):
            acc,_=metrics(r,'relative')
            hit=acc[:4].min((0,3,4))==1
            z=acc[[0,2]].mean((3,4))
            rank[j][np.ix_(ix,ix)]=z.mean(0);allok[j][np.ix_(ix,ix)]=hit
            p=names['source'].tolist().index(level)
            require(np.allclose(z.diagonal(axis1=1,axis2=2).T,prior[p,ix]),'replay')
            require(np.array_equal(hit.diagonal(),two[p,ix].all(1)),'paired')
            codes=[bank[i]['code']for i in ix]
            if 'DUMU'not in codes:continue
            for excluded in ['none','otherColors']+[c for c in codes if c!='DUMU']:
                left=[i for i,c in enumerate(codes)if c!=excluded and (excluded!='otherColors'or bank[ix[i]]['gold']==bank[ix[codes.index('DUMU')]]['gold'])]
                who=left.index(codes.index('DUMU'));sub=(np.array(left)[:,None]*6+np.arange(6)).ravel()
                for method in ['raw','center','relative']:
                    pred,s=metrics(r[np.ix_(sub,sub)],method)
                    own=pred[:,who,who]
                    gap=[]
                    for k in range(6):
                        u=s[k,who]if k%2==0 else s[k,:,who]
                        gap.append((u[who]-np.delete(u,who,axis=0).max(0)).min())
                    cases.append(dict(level=level,method=method,exclude=excluded,n=len(left),hits=int((own[:4]==1).sum()),science=int((own[4:]==1).sum()),
                        minCur=min(gap[:2]),minOld=min(gap[2:4]),minSci=min(gap[4:]),wins=[int((v==1).sum())for v in own]))
    for same in [False,True]:
        blocks=partitions(bank,g,hard,same)
        ind=np.array(sorted(sum(blocks,[])))
        require(np.all(hard[ind])and len(np.unique(ind))==len(ind),'panel')
        ex=[bank[i]for i in ind]
        counts=Counter(v['genus']for v in ex)
        wt=np.array([1./(len(counts)*counts[v['genus']]) for v in ex])
        rng=np.random.default_rng(4554);draws=20000
        p=np.empty((draws,n),np.int32)
        for b in blocks:p[:,b]=np.array(b)[rng.random((draws,len(b))).argsort(1)]
        p=p[:,ind]
        for field in [rank,allok]:
            both=np.stack([v[ind[None,:],p]@wt for v in field],1)
            actual=field[:,ind,ind]@wt
            adj=both-both.mean(0);d=actual-both.mean(0)
            rise=adj-adj[:,:1];improve=d-d[:1]
            for j,k in enumerate(levels):
                def pv(null,x):return (1+int((null>=x-1.e-10).sum()))/(1+draws)
                summary.append(dict(same=same,level=k,read='rank'if field is rank else 'all',**meta49(ex),blocks=len(blocks),obs=actual[j],expected=both[:,j].mean(),
                  p=pv(adj[:,j],d[j]),maxP=pv(adj.max(1),d[j]),maxOverInput=pv(rise.max(1),improve[j]),gapVs0=actual[j]-actual[0]))
        details={str(i):[bank[j]['code']for j in b]for i,b in enumerate(blocks)}
        fname=folder/('same.json'if same else 'all.json')
        if store:save(fname,details)
        else:require(read(fname)==details,'labels')
    for k,x in [('dumu',cases),('shuffle',summary)]:check41(folder,k+'.csv',x,store)
if __name__=='__main__':
    spec=dict(SPEC,analysis="Diagnostic only, selected DUMU after inspection. Common vs two scientific names in both directions across two prompt pairs, plus scientific-only eight. Drop each rival retaining all forms and recenter; raw, center only and relative. On strict >=4 evaluation queries, within-genus code-order disjoint swap blocks having no cross token/trigram conflict, optionally within color. Other rivals stay in gallery. Shuffle entire common sets among eligible owners within each block 20000 times, preserving both forms and all frames. Compare average one-way rank1, all 16, max over 13 centered sources. Descriptive null, no biological randomization or fresh confirmation.")
    calc(protocol('controls',spec,['suffix','rank','alias','controls'],['rank','isolated']),run)

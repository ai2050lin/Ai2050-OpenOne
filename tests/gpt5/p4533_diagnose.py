"""Conditional permutation of rival-name assignments with fixed forecasts."""
import p4524_base
from p4533_score import *
def diag33(q,log):
    m=panel28(M33);E=panel28(E33);f=panel28(F33);a,b=panels33(m,'evaluation')
    same=E['evaluationSame'];tr=E['evaluationTruth'];ids=m['gen'][b];d=docs31();bg=m['bg'][:,b-164,0]
    toks=[set(t['ids'][t['start']:t['pos'][0]+1])for t in d];words=[t['name'].lower().split()[0]for t in d]
    clean=np.array([not toks[x]&toks[y]for x,y in bg.T]);first=np.array([words[x]==words[y]for x,y in bg.T])
    r=readcsv16(M31);groups=[np.flatnonzero(ids==g)for g in np.unique(ids)]
    rng=np.random.default_rng(4533);n=8192
    P=np.tile(np.arange(len(b),dtype=np.int16),(n+1,1))
    for g in groups:
        if len(g)>1:P[1:,g]=g[np.argsort(rng.random((n,len(g))),axis=1)]
    # Row r identifies the assignment from visible taxon indices to alias indices.
    Q=np.argsort(P,axis=1).astype(np.int16)
    pan=dict(assignment=P,clean=clean,first=first);rows=[];cases=[]
    for label in ['all','within']:
        flag=np.ones(len(a),bool)if label=='all'else same.sum(1)>=2
        mask=np.ones_like(same[flag])if label=='all'else same[flag]
        truth=tr[:,flag];W=family33(a[flag]);scores={}
        for name in ['mixed','native','mean','spelling','genusLex']:
            X=f[name][:,flag];L=np.where(mask[None],truth,-np.inf);V=np.where(mask[None],X,-np.inf)
            y=L.argmax(2);p=V.argmax(2)
            unique=(V.max(2)>np.partition(V,-2,axis=2)[:,:,-2]+1e-7)&(L.max(2)>np.partition(L,-2,axis=2)[:,:,-2]+1e-7)
            draw=np.zeros(n+1,int)
            for h in range(6):
                target=P[:,p[h]] if h%2==0 else Q[:,p[h]]
                draw+=((target==y[h])&unique[h]).sum(1)
            ok=(p==y)&unique;scores[name]=ok.astype(float)
            need(int(draw[0])==int(ok.sum()),'score')
            prob=float((draw>=draw[0]).mean())
            pan[label+name]=draw
            row=dict(scope=label,method=name,n=y.size,hit=int(draw[0]),null=float(draw[1:].mean()),
               low=float(np.quantile(draw[1:],.025)),high=float(np.quantile(draw[1:],.975)),
               p=prob,adj10=min(1.,10*prob),nSubjects=len(a[flag]),families=len({r[g]['family']for g in a[flag]}))
            ci21(row,'gain',W@(scores['mixed']-scores[name]).mean(0))
            rows.append(row)
            for sub,cond in [('sameFirst',first[y]),('differentFirst',~first[y]),('noToken',clean[y]),
                      ('sharedToken',~clean[y]),('targetGenus',same[flag][np.arange(len(a[flag]))[None,:],y])]:
                cases.append(dict(scope=label,method=name,group=sub,n=int(cond.sum()),hit=int((ok&cond).sum()),
                      distinctTruth=len(set(y[cond])),subjects=int(cond.any(0).sum())))
            log(label+' '+name,len(rows),10)
    archive20(D33,**pan)
    return dict(visibleTaxonToOther=True,seed=4533,draws=n,multi=sum(len(g)>1 for g in groups),
        sharedFirst=int(first.sum()),noToken=int(clean.sum()),limit='Exploratory conditional null only: given fixed scores on each side and taxonomy, random species assignments within genus. Opposite direction uses the inverse. First-word and no-token subsets depend on true identities, descriptive only.'),cases,rows
if __name__=='__main__':stage33(D33,diag33,'Post hoc. Permute rival species pairing only within genus; common draw over all targets, inverse for other view. 8192 one-sided tests plus observed, 5 methods x 2 populations. Separate word and token strata, descriptive.',[M33,F33,E33,S33],['p4533_score.py'])

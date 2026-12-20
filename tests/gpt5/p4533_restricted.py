"""Exploratory blocked assignment null, preserving zero token overlap on both rival names."""
import p4524_base
from p4533_base import *
U33=R33/'restricted'
def strict33(q,log):
    m=panel28(M33);E=panel28(E33);f=panel28(F33);a,b=panels33(m,'evaluation');n=8192
    same=E['evaluationSame'];tr=E['evaluationTruth'];g=m['gen'][b];clean=panel28(D33)['clean']
    d=docs31();u=m['bg'][:,b-164,0]
    toks=[set(t['ids'][t['start']:t['pos'][0]+1])for t in d]
    rng=np.random.default_rng(45331);P=np.tile(np.arange(len(b),dtype=np.int16),(n+1,1))
    cases=[];rows=[];pan={}
    for num,gen in enumerate(np.unique(g[clean])):
        members=np.flatnonzero((g==gen)&clean);l=len(members)
        if l<=1:continue
        allowed=np.array([[not toks[u[0,x]]&toks[u[1,y]] for y in members] for x in members])
        need(allowed.diagonal().all(),'original')
        done=tries=0
        while done<n:
            trial=np.argsort(rng.random((2048,l)),axis=1)
            compatible=allowed[np.arange(l),trial].all(1)
            kept=trial[compatible][:n-done];tries+=2048
            P[1+done:1+done+len(kept),members]=members[kept]
            done+=len(kept)
            need(tries<4194304,'insufficient accepted permutations '+str(gen))
        cases.append(dict(genus=gen,size=l,edges=int(allowed.sum()),proposals=tries))
        if len(cases)%25==0:log('blocks',num+1,len(np.unique(g[clean])))
    Q=np.argsort(P,axis=1).astype(np.int16);pan['assignment']=P
    movable=(P[1:]!=P[0]).any(0)
    for label in ['all','within']:
        flag=np.ones(len(a),bool)if label=='all'else same.sum(1)>=2
        mask=np.ones_like(same[flag])if label=='all'else same[flag]
        L=np.where(mask[None],tr[:,flag],-np.inf);y=L.argmax(2);subset=clean[y]
        for name in ['mixed','native','mean','spelling','genusLex']:
            V=np.where(mask[None],f[name][:,flag],-np.inf);p=V.argmax(2)
            valid=(V.max(2)>np.partition(V,-2,axis=2)[:,:,-2]+1e-7)&(L.max(2)>np.partition(L,-2,axis=2)[:,:,-2]+1e-7)
            draw=np.zeros(n+1,int)
            for h in range(6):
                match=(P if h%2==0 else Q)[:,p[h]]
                draw+=((match==y[h])&valid[h]&subset[h]).sum(1)
            prob=float((draw>=draw[0]).mean());pan[label+name]=draw
            rows.append(dict(scope=label,method=name,n=int(subset.sum()),hit=int(draw[0]),null=float(draw[1:].mean()),
                 nullLo=float(np.quantile(draw[1:],.025)),nullHi=float(np.quantile(draw[1:],.975)),p=prob,adj10=min(1.,10*prob),
                 variable=int(movable[y].sum()),movableHit=int(((p==y)&movable[y]&valid).sum())))
        log(label,len(rows),10)
    archive20(U33,**pan)
    return dict(clean=int(clean.sum()),movable=int(movable.sum()),blocks=len(cases),limit='Condition on genus and zero token overlap of all originally clean rival pairs. All other identities frozen. Uniform exact rejection sampler per block, Monte Carlo tail. Repeated prompts share mappings, reverse uses inverse. Includes singleton wins in both actual and random. No optimization.'),cases,rows
if __name__=='__main__':stage33(U33,strict33,'Exploratory, after observing first-word concentration. Fixed rival profiles, only randomize originally zero-overlap pairs within genus, require zero overlap after re-pairing, one shared draw with inverse. Evaluate top1 only when true strongest rival is in this subset, 8192 draws, 10-test correction.',[M33,E33,F33,D33])

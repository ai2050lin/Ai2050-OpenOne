"""Count all possible unordered quartet donors to obtain conditional expectation for 330-way agreement."""
import math,itertools
import p4524_base
from p4538_geometry import *
X38=R38/'exact'
EXT38=dict(scope='After 13 jointly correct assignments. Descriptive only. Within each of 38 genera exchange the full 4-query profile of all participating species. Keep original graph. Enumerate every unordered possible 4-species donor set. Conditional on the set and its stable winning split with the right two hues there is 1 favorable labeling of 6 directed binary assignments. Report exact expectation, not a tail probability. In joint hits omit each true member separately or each side together, replace with the mean of the other species in this genus excluding ALL four. No rank selection, no intervention.')
def stable38(X):
    Z=np.stack([(X[:,0]+X[:,s])-(X[:,r]+X[:,t])for s,r,t in SPLIT38],axis=1)
    W=top38(np.ptp(Z,axis=-1).swapaxes(1,2))
    B=Z[np.arange(len(X))[:,None],W,np.arange(4)[None,:]]
    h,l=top38(B),top38(-B)
    code=W*121+h*11+l
    valid=((W>=0)&(h>=0)&(l>=0)&(code==code[:,:1])).all(1)
    return np.where(valid,code[:,0],-1)
def exact38(q,log):
    m=panel28(M34);j=panel28(J36);a=j['quartets'];c=j['c'];d=j['d']
    V=fields38()['contrast'].reshape(-1,4,11).astype(float)
    g,gi,f,w,W=qweight38(m,a,j['primary'])
    need(j['primary'].all()and (c<d).all(),'ordering')
    obs=panel28(G38)['contrastFlags'][:,:,0].all(1)
    target=c.astype(int)*11+d
    observed=np.bincount(gi,weights=w*obs,minlength=len(g))
    expected=np.zeros(len(g));raw=0.;cases=[];rows=[];total=0
    for k,name in enumerate(g):
        sub=np.flatnonzero(gi==k);top=np.unique(a[sub]);freq=np.zeros(121);n=0
        it=itertools.combinations(top,4)
        while batch:=list(itertools.islice(it,4096)):
            pred=stable38(V[np.array(batch)])
            pair=pred[pred>=0]%121;u=pair//11;v=pair%11
            freq+=np.bincount(np.minimum(u,v)*11+np.maximum(u,v),minlength=121)
            n+=len(batch)
        need(n==math.comb(len(top),4),'exhaustive')
        total+=n;chance=freq[target[sub]]/(6*n)
        expected[k]=w[sub]@chance;raw+=chance.sum()
        got=stable38(V[a[sub]])==target[sub]
        need(np.array_equal(got,obs[sub]),'alternate')
        rows.append(dict(genus=name,family=f[k],n=len(sub),species=len(top),donors=n,stable=int(freq.sum()),hits=int(got.sum()),
            expectation=chance.sum(),rate=observed[k],expectedRate=expected[k]))
        for ii in sub[got]:
            names=a[ii];t=target[ii];other=np.setdiff1d(top,names)
            need(len(other)>0,'replacement')
            x=V[names];mu=V[other].mean(0)
            masks=[[0],[1],[2],[3],[0,1],[2,3]]
            drop=np.repeat(x[None],len(masks),axis=0)
            for h,js in enumerate(masks):drop[h,js]=mu
            ok=stable38(drop)==t
            cases.append(dict(index=ii,genus=name,c=c[ii],d=d[ii],ids=' '.join(map(str,names)),
                donors=len(other),dropOne=''.join(str(int(z))for z in ok[:4]),dropLeft=bool(ok[4]),dropRight=bool(ok[5]),
                anyOne=bool(ok[:4].any()),anySide=bool(ok[4:].any())))
        if k%5==0 or k==len(g)-1:log(name,k+1,len(g))
    result=dict(spec=EXT38,donorSets=total,members=len(np.unique(a)),hits=int(obs.sum()),hitGenera=int((observed>0).sum()),
        expectedCount=float(raw),surviveOne=sum(v['anyOne']for v in cases),surviveSide=sum(v['anySide']for v in cases))
    for key,b in [('actual',observed),('null',expected),('gain',observed-expected)]:summarize38(result,key,W@b)
    return result,cases,rows
if __name__=='__main__':stage38(X38,exact38,EXT38,[G38],['p4538_pairs.py','p4538_geometry.py'])

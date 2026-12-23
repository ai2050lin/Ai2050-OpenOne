"""Cross-form four-way among congeners with identical registered hue. No score selection."""
from itertools import combinations
from p4557_anchors import *
def grams(s):
    h=s.lower()
    return {h[i:i+3]for i in range(len(h)-2)if h[i:i+3].isalpha()}
def run(d,store):
    mat=doc();sub=mat['subjects'];names=np.array([x['genus']for x in sub]);n=len(names)
    ref=p56.field('internal');g=field('gates');s=field('rolling')
    tables={'emb':ref['gram0'][0,0],'F':g['gram'][0],'focus':p56.field('focus')['gram16'][0,0],
        'C':g['gram'][1],'actual':g['gram'][2],'local':g['gram'][4],'roll256':s['gram'][1],'active256':s['gram'][3]}
    lookup=np.full((n,n),-1,int);lookup[tuple(ref['edges'].T)]=np.arange(len(ref['edges']))
    labels=list(tables);counts=np.zeros((2,n),int);vals=np.zeros((2,n,len(labels),3))
    def span(i,k):
        r=mat['rows'][4*i+k];return set(r['ids'][r['pos'][4]:r['pos'][5]+1])
    for genus in sorted(set(names)):
        v=np.flatnonzero(names==genus)
        if len(v)<6:continue
        gold=np.array([sub[i]['gold']for i in v])
        q=np.array([c for hue in set(gold)for c in combinations(np.flatnonzero(gold==hue),4)],int)
        if not len(q):continue
        overlap=np.array([[bool(grams(sub[i]['names'][1])&grams(sub[j]['names'][0])or span(i,0)&span(j,1))for j in v] for i in v])
        clean=~overlap[q[:,:,None],q[:,None,:]].any((1,2))
        for mode,h in enumerate([q,q[clean]]):
            if not len(h):continue
            counts[mode,v]=np.bincount(h.ravel(),minlength=len(v))
            # direct, external genus reference excluding these four, all four decisions with external reference
            I=np.eye(len(v))[h];H=I-(1-I.sum(1,keepdims=True))/(len(v)-4)
            for j,M in enumerate(tables.values()):
                G=M[lookup[np.ix_(v,v)]].astype(float)
                A=assignment(G,I);B=assignment(G,H)
                X=np.stack([A.mean(-1),B.mean(-1),(B==1).all(-1)],-1)
                for l,idx in enumerate(v):
                    if counts[mode,idx]:vals[mode,idx,j]=X[h==l].mean(0)
    rows=[];allrows=[]
    for mode,kind in enumerate(['same','sameDisjoint']):
        use=np.flatnonzero(counts[mode])
        if not len(use):continue
        for tag,idx,agg in sets([sub[k]for k in use]):
            q=use[idx];raw=vals[mode,q]
            for j,key in enumerate(labels):
                a,b,c=raw[:,j].T
                rows.append(add(dict(**tag,screen=kind,arm=key,quartets=int(counts[mode,q].sum()//4)),agg,
                    dict(direct=a,outside=b,all4=c,vsChance=b-.25,vsDirect=b-a,
                        vsEmb=b-raw[:,0,1],vsCut=b-raw[:,3,1],vsActive=b-raw[:,7,1]),{}))
        for i in use:
            a=dict(screen=kind,code=sub[i]['code'],n=int(counts[mode,i]))
            a.update({k:vals[mode,i,j,1]for j,k in enumerate(labels)})
            allrows.append(a)
    require(int(counts[0].sum())>0 and (counts[0]>=counts[1]).all(),'coverage')
    for k,v in [('results',rows),('detail',allrows)]:check41(d,k+'.csv',v,store)
    pack(d,'matched.npz',dict(counts=counts,values=vals),store)
if __name__=='__main__':
    spec=dict(SPEC,method="Exploratory alternative-explanation challenge. Genus with >=6 species, every quartet of equal registered hue, opposite prefix and register in both directions, genus means excluding all four candidates. Also discard quartet if ANY of 16 common x scientific comparisons shares a token ID or an alphabetic trigram. Species average first, then equal genus for >=4 families, species mean only for smaller samples. Candidate sets reused, never independent. No score-dependent selection. External lookup requires known genus and labels to construct challenge. No control for descriptive meaning or learned frequencies.")
    calc(protocol('same',spec,['same','anchors'],['anchors','gates','rolling']),run)

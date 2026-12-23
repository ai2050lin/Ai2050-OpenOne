"""Post-selection multiplicity check. One identity reassignment per genus, shared across eight comparisons."""
from p4556_base import *
def run(d,store):
    doc=data();sub=doc['subjects'];keys=np.asarray([x['genus']for x in sub]);n=len(sub)
    field0=field('internal');field1=field('focus')
    lookup=np.full((n,n),-1,int);lookup[tuple(field0['edges'].T)]=np.arange(len(field0['edges']))
    matches=table('stable','owners')
    F=field0['score'];H=field1['score'];transfer=field('bridge')['score']
    rng=np.random.default_rng(4556);loops=20000
    selections=[];result=[];raw={}
    for part in ['old','ext']:
        for how in ['raw','centered']:
            null=np.zeros((2,loops),int);obs=0;places=0;nonUnique=0;eligible=0
            for genus in sorted({q['genus']for q in sub if q['part']==part}):
                ix=np.flatnonzero(keys==genus);m=len(ix)
                if m<4:continue
                eligible+=m
                center0=np.eye(m)-np.ones((m,m))/m if how=='centered'else np.eye(m)
                def wins(A):return (A>=A.max(1,keepdims=True)-1.e-7)&((A>=A.max(1,keepdims=True)-1.e-7).sum(1,keepdims=True)==1)
                stable=np.ones((m,m),bool)
                for z in [field0,field1]:
                    M=z['gram16'][0,0][lookup[np.ix_(ix,ix)]].astype(float)
                    def K(a,b):return center0@M[:,:,a,b]@center0
                    def cosine(a,b):return K(a,b)/np.sqrt((np.diag(K(a,a))[:,None]*np.diag(K(b,b))[None,:]).clip(1.e-18))
                    for f in [0,1]:
                        A=cosine(f*2,2*(1-f)+1)
                        stable&=wins(A)&wins(A.T).T
                places+=int(stable.sum());obs+=int(stable.trace())
                gold=np.asarray([sub[j]['gold']for j in ix])
                for rule in [0,1]:
                    for group0 in ([np.arange(m)]if rule==0 else [np.flatnonzero(gold==k)for k in sorted(set(gold))]):
                        if rule and len(group0)>1:nonUnique+=len(group0)
                        a=stable[np.ix_(group0,group0)]
                        if a.any():
                            p=rng.random((loops,len(group0))).argsort(1)
                            null[rule]+=a[np.arange(len(group0)),p].sum(1)
                for j in np.where(stable.diagonal())[0]:
                    i=ix[j];s=sub[i]
                    hits=lambda v,k:classify(v[i,...,k,:11]).reshape(-1).tolist()
                    before=hits(F,0)+hits(H,0)
                    selections.append(dict(part=part,method=how,code=s['code'],scientific=s['names'][0],common=s['names'][1],n=m,
                      genus=genus,gold=s['gold'],right=before.count(s['gold']),top=before,cut16=hits(F,1),cut8=hits(F,5),joint=hits(transfer,4)))
            expected={v['code']for v in matches if v['part']==part and v['method']==how and int(v['both'])==1}
            require(expected=={v['code']for v in selections if v['part']==part and v['method']==how},'rebuild')
            raw[part+how]=null
            for j,k in enumerate(['genus','genus+color']):
                result.append(dict(panel=part,method=how,within=k,n=eligible,movable=nonUnique if j else eligible,
                    anyMatch=places,observed=obs,mean=float(null[j].mean()),q95=float(np.quantile(null[j],.95)),p=(1+int((null[j]>=obs).sum()))/(loops+1)))
    check41(d,'candidates.csv',selections,store);check41(d,'control.csv',result,store)
    pack(d,'null.npz',raw,store)
if __name__=='__main__':
    spec=dict(SPEC,scope2="Exploratory, 20,000 seeded permutations of assignment of scientific aliases within genus, or within genus and catalog color holding singletons. Keep full candidate pools. One mapping shared in all contexts with its inverse for reverse lookups, no assumption of independence across views. Rebuild reciprocal winners. No correction for exploratory choice of layer or metric. Cannot resolve linguistic morphology and botanical descriptor semantics.")
    calc(protocol('permutation',spec,['permutation'],['stable','bridge','focus']),run)

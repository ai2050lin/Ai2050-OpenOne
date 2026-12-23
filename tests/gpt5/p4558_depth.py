"""Across-register agreement versus spelling and color, with early assembly on shared frames."""
from p4558_measure import *
def angle(raw,lookup,a,b):
    # Cosine of A-B common and A-B scientific, both on unit name vectors
    scores=[]
    for f in range(2):
        for h in range(2):
            x=2*f;y=2*h+1
            def val(i,j):return raw[lookup[i,j],x,y]
            numerator=val(a,a)+val(b,b)-val(a,b)-val(b,a)
            scale=((2-2*raw[lookup[a,b],x,x])*(2-2*raw[lookup[a,b],y,y])).clip(min=1.e-20)**.5
            scores.append(numerator/scale)
    return np.stack(scores,1)
def study(d,store):
    pairs=read(D/'materials/local/pairs.json');data=field('joint')
    n=len(doc()['subjects']);L=np.full((n,n),-1,int);L[tuple(data['edges'].T)]=np.arange(len(data['edges']))
    a,b=np.array([p['ids']for p in pairs]).T
    require((L[a,b]>=0).all(),'same genus')
    out={};rows=[];eg=[]
    for layer in (0,4,8,12,16,20,28,36):
        z=data['gram'+str(layer)].astype(float)
        scores=np.stack([angle(v,L,a,b)for v in z]);out['h'+str(layer)]=scores
        across=score49(scores[:,:,[1,2]]).mean(-1);within=score49(scores[:,:,[0,3]]).mean(-1)
        c=scores[:,:,[1,2]].mean(-1)
        if not layer:emb=across[1]
        for j,key in enumerate(['C','F','R'][:len(z)]):
            for sample,keep in [('all',np.ones(len(a),bool)),('plain',np.array([v['plain']for v in pairs]))]:
                for g,i,agg in split(pairs,keep):
                    rows.append(add(dict(**g,arm=key,level=layer,sample=sample),agg,
                        dict(hit=across[j,i],sameFrame=within[j,i],cos=c[j,i],vsC=across[j,i]-across[0,i],
                        vsEmb=across[j,i]-emb[i],margin=c[j,i]-c[0,i]),{}))
            for code in ['CAVE8','LIPR','SIDI2','TRCE9','SACA8']:
                idx=np.array([q for q,p in enumerate(pairs)if code in p['code']and p['plain']])
                if len(idx):eg.append(dict(code=code,arm=key,level=layer,n=2*len(idx),hit=2*across[j,idx].sum(),margin=c[j,idx].mean()))
    pack(d,'scores.npz',out,store)
    check41(d,'layers.csv',rows,store);check41(d,'examples.csv',eg,store)
if __name__=='__main__':
    spec=dict(SPEC,readout="Sign of cosine of A-B after form-specific name averaging and unit length, opposite focus prefix primary. Same prefix secondary. F,C,R and hs0 baseline. All length-matched donors, report same gold and disjoint spelling stratum. Endpoints are assignments, not correct flower colors.")
    calc(protocol('depth',spec,['depth','measure','joint'],['joint','materials']),study)

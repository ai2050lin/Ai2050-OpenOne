"""Paired specificity. Compare the actual c,d contrast to all 54 alternative unordered color axes."""
import p4524_base
from p4536_natural import *
V36=R36/'axis'
AXIS36=dict(core=SPEC36['controls'],plan='For unique A,B,d, measure transfer excess both orders minus swapping, for c:d vs nine other contrasts keeping c, nine keeping d, and 36 holding neither. Same A,B and questions each time. Both unadjusted and P4534 letter-regressed scores. Family bootstrap on paired differences, 8192 two-sided family sign flips only descriptive (symmetric cluster null). Contrast is exchange of score order, not a factual win. Average across axes within each case.')
def axis36(q,log):
    m=panel28(M34);e=panel28(E34);p=panel28(M36);c=p['c'];d=p['d']
    i,j,k=p['triple'].T
    u,loc,idx=np.unique(np.stack([i,j,d],1),return_index=True,return_inverse=True,axis=0)
    a,b=u[:,:2].T;h1=c[loc];h2=d[loc]
    l,r=np.triu_indices(11,1)
    code=2*((h1[:,None]==l)|(h1[:,None]==r))+((h2[:,None]==l)|(h2[:,None]==r))
    sizes=[36,9,9,1];cats=['neither','keepD','keepC','reference']
    masks=[code==z for z in range(4)]
    need(all(np.all(t.sum(1)==n)for t,n in zip(masks,sizes)),'edge counts')
    rows=[];cases=[];bundle={}
    scopes=[s for s in book(M36)['scopes']if s!='development']
    for h,field in enumerate(['Y','R']):
        Y=e[field];profile=Y[a]-Y[b]
        Z=profile[:,:,:,l]-profile[:,:,:,r]
        sign=sign36(Z[:,0])*sign36(Z[:,1])
        own=(sign==1).all(1);swap=(sign==-1).all(1)
        def av(x):return np.stack([(x*mask).sum(1)/size for mask,size in zip(masks,sizes)],-1)
        raw=np.stack([av(own),av(swap),av(own)-av(swap),av((sign==0).any(1))],-1)
        bundle[field]=raw
        for s in scopes:
            ind,g,f,agg,W,_=groups36(m,p,s)
            v=agg(raw[idx[ind]])
            boots=(W@v.reshape(len(g),-1)).reshape(len(W),4,4)
            ids,fi=np.unique(f,return_inverse=True)
            flips=(2*np.random.default_rng(4536).integers(2,size=(8192,len(ids)))-1)[:,fi]
            for gi,name in enumerate(g):
                cases.append(dict(scope=s,field=field,genus=name,family=f[gi],**dict(zip(cats,v[gi,:,2]))))
            for j0,cat in enumerate(cats):
                row=dict(scope=s,field=field,axis=cat,genera=len(g),families=len(ids),axes=sizes[j0])
                for h0,key in enumerate(['own','swap','net','tie']):ci21(row,key,boots[:,j0,h0])
                difference=boots[:,3,2]-boots[:,j0,2];ci21(row,'refMinus',difference)
                def randprob(val):
                    x=flips@val
                    return float((1+(np.abs(x)>=abs(val.sum())-1e-10).sum())/8193)
                row['flipP']=randprob(v[:,j0,2])
                row['diffP']=randprob(v[:,3,2]-v[:,j0,2])
                row['mde']=float(2.8*difference[1:].std(ddof=1))
                rows.append(row)
        log('field',h+1,2)
    archive20(V36,uid=u,labels=h1,**bundle)
    return dict(rule=AXIS36,unique=len(u),categories=cats,
        limits='Alternate axes have different score distributions. A net excess is not evidence of knowledge or lack thereof. Residual R uses P4534 lexical fit. No p-value used to upgrade a candidate.'),cases,rows
if __name__=='__main__':stage36(V36,axis36,AXIS36,[M36,N36],['p4536_natural.py','p4534_behavior.py'])

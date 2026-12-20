"""State and lexical enrollment similarities, with one frozen competition rule."""
import p4524_base
from p4531_base import *
def sides31(m):
    t=m['train'];u=m['ids']
    return dict(development=(np.flatnonzero(t[:164]),np.flatnonzero(t[u])),
                evaluation=(np.flatnonzero(~t[:164]),np.flatnonzero(~t[u])),
                full=(np.arange(164),np.arange(len(u))))
def eligible31(m):
    return np.arange(6932,7588).reshape(164,4)[m['train'][:164]].ravel()
def dot31(x,m):
    # Support names only. No historical query in centering or key construction.
    z=unit23(x);z=unit23(z-z[eligible31(m)].mean(0))
    return z[6932:7588]@z.T
def max31(f):
    return f.reshape(164,2,2,-1).max(2).astype(np.float32)
def rivals31(s):
    # Return max OTHER score per target for each input, without knowing the owner.
    v=s.max(0);w=s.argmax(0);col=np.arange(len(v))
    x=s.copy();x[w,col]=-np.inf
    r=np.broadcast_to(v,s.shape).copy();r[w,col]=x.max(0)
    return r
def suppress31(s):
    r=rivals31(s)
    return np.maximum(0.,s-r)/np.maximum(1.e-7,1.-r)
def metrics31(s,ids,ix,m,pool,method,op):
    # s rows refer to ids and columns to ix. Keep original queries and enrollment separate.
    need(s.shape==(len(ids),len(ix)) and np.isfinite(s).all(),'scores')
    owner=m['owner'][ix];six=m['six'][ids];group=m['group'][ids]
    rows=[];panel=[];codes=readcsv16(M31)
    best=rivals31(s)
    for j,i in enumerate(ids):
        p=owner==i;hist=p&(ix<484);n=~p
        lo=float(s[j,p].min());hi=float(abs(s[j,n]).max());weak=int(ix[np.flatnonzero(p)[np.argmin(s[j,p])]])
        adversary=int(ix[np.flatnonzero(n)[np.argmax(abs(s[j,n]))]])
        gap=lo-float(s[j,n].max());limit=lo-5*hi
        sortedAll=gap>1e-7;rank=bool((s[j,hist]>best[j,hist]+1e-7).all())
        other=codes[m['ids'][adversary]];row=codes[i]
        near=other['family']==row['family']and other['genus']==row['genus'];same=other['color']==row['color']
        rows.append(dict(pool=pool,method=method,op=op,code=row['code'],group=int(group[j]),six=bool(six[j]),
            rank=rank,gap=gap,ordered=sortedAll,on=lo,off=hi,passed=lo>=.5 and hi<=.1,scaleUpper=lo>0 and limit>=0.,
            weakest=weak,rival=adversary,other=other['code'],sameGenus=near,sameColor=same))
        panel.append([rank,sortedAll,lo>=.5,hi<=.1,lo>=.5 and hi<=.1,lo>0 and limit>=0.,near,same])
    A=np.array(panel,bool);passed=A[:,4]
    out=dict(pool=pool,method=method,op=op,n=len(ids),**{key:int(A[:,j].sum())for j,key in enumerate(
        ['rank','ordered','on','off','passed','scaleUpper','sameGenus','sameColor'])},
        joint=int((passed&six).sum()),order40=int((A[:,1]&(group==0)).sum()),order110=int((A[:,1]&(group==1)).sum()),
        pass40=int((passed&(group==0)).sum()),pass110=int((passed&(group==1)).sum()),
        pass14=int((passed&(group==2)).sum()),passCodes=' '.join(row['code']for row in rows if row['passed']))
    return rows,out
def summarize31(pan,m,log):
    rows=[];cases=[]
    for key,x in pan.items():
        raw=x.max(axis=1).astype(float)
        for pool,(ids,ix)in sides31(m).items():
            s=raw[np.ix_(ids,ix)]
            for op,sc in [('raw',s),('subtract',suppress31(s))]:
                r,v=metrics31(sc,ids,ix,m,pool,key,op)
                cases.extend(r);rows.append(v)
    return cases,rows
SITE31=dict(name12=(12,0),both20=(20,2),last27=(27,3),last34=(34,3),both34=(34,2))
def static31(q,log):
    m=sites31();docs=docs31();features={}
    C=[grams24(r['name'])for r in docs]
    T=[set(r['ids'][r['start']:r['pos'][0]+1])for r in docs]
    L=[{r['name'].split()[0].lower()}for r in docs]
    for k,v in [('chars',C),('tokens',T),('firstWord',L)]:features[k]=max31(binary24(v[6932:7588],v))
    log('spelling',1,7)
    for j,(k,(l,p)) in enumerate(SITE31.items()):
        x=B17(fetch30(m['origin'],l,p)).astype(float)
        features[k]=max31(dot31(x,m));log(k,2+j,7)
    for v in features.values():need(v.shape==(164,2,8208)and abs(v).max()<=1.000001,'similarity')
    cases,rows=summarize31(features,m,log)
    O=panel28(O29)['response'];base=O[:,:,0]*O[:,:,1]
    owner=m['owner']
    old=np.hstack([base,(owner[6932:]==np.arange(164)[:,None]).astype(float)])
    for pool,(ids,ix)in sides31(m).items():
        r,v=metrics31(old[np.ix_(ids,ix)],ids,ix,m,pool,'legacy','xy')
        if pool=='full':need(v['passed']==3 and v['rank']==86 and v['joint']==0,'legacy')
        cases.extend(r);rows.append(v)
    archive20(S31,**features)
    log('scores',7,7)
    return dict(limit='Cosines centered after unit normalization on development enrollment only. Max across two orders and two anchor names. No cue or answers used. firstWord is a text control, not a taxon lookup. Legacy xy uses a global supervised calibration and exact fit constraints, so only a contextual benchmark.'),cases,rows
RULE31='Four anchors per target, best across orders then across names. For each query and target let s be largest centered cosine, c highest score among competing identities. Fixed attenuation max(0,s-c)/max(1e-7,1-c), compared to s. Effective only if it preserves positives AND improves protection. All sets separately incl actual enrollment. Positive gain feasibility diagnostic only. Evaluate ranking histories vs other selectors and ordering all positives vs all negatives separately. New methods use no historical names to define scores. Never tune attenuation.'
if __name__=='__main__':
    stage31(S31,static31,RULE31+' Text controls first word, character bi/trigrams, exact token sets. Name12, first joint boundary20 and 34, terminal 27/34. Legacy xy reproduced. Same threshold at all positions.',[M31],['p4524_base.py'])

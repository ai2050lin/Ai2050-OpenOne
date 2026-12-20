"""Control for re-used species without reducing the candidate competition."""
import p4524_base
from p4527_expansion import *
X27=R27/'exposure'
def exposure27(q,log):
    m=bundle27('fresh');r=m['a'];P=m['pairs'];i,j=P.T
    old={v['code']:v for v in ref15()}
    raw=read(D27/'questions.json');ids={tuple(v['ids']) for v in raw}
    seen=set();counts={}
    for tag in HIST15:
        f=olddir(tag);files15(f,['questions.json']);v=read(f/'questions.json')['cases']
        used={x['code']for x in v if x['field']=='flower'}
        h={tuple(x['ids'])for x in v}
        seen.update(used)
        counts[tag]=dict(overlap=len(used&{x['code']for x in r}),exact=len(ids&h))
        need(not ids&h,'historical duplicate')
    untouched=np.array([x['code']not in seen for x in r])
    need(np.array_equal(untouched,np.array([not bool(old.get(x['code'],{}).get('past'))for x in r])),'history')
    need(len(seen)==812 and int(untouched.sum())==792,'prior')
    simple=untouched[i]&untouched[j];log('earlier questions',1,3)
    a=np.load(V27/'local/panel.npz');b0=np.load(I27/'local/panel.npz')
    perf=b0['fresh_stats'][:,:,0];y=np.load(Y27/'local/panel.npz')
    z,w=obs27(m,q);loss=[]
    for k in ('science_cross','alias_cross'):
        Y=z[:,int(k=='science_cross'),::-1]
        err=y[k]-Y[...,None]
        loss.append(((err[i]-err[j])**2).mean((1,2)))
    mo=METHODS27;hits=a['correct']
    E=np.load(E27/'local/panel.npz');U=np.load(B27/'local/panel.npz')
    cols={'raw':b0['fresh_ranks'][mo.index('combined')],'adjusted':U['combined_rank'],'large':E['combined_rank'][:,:895]}
    cases=[];rows=[]
    for k,t in enumerate(r):
        cases.append(dict(taxon=t['taxon'],code=t['code'],prior=not untouched[k],right=hits[k],
            **{key:int(rank[:,k].max())for key,rank in cols.items()}))
    for tag in ('clean','support','weak','wrong','tie','newGenus','same','different','weakSame','weakDifferent','sameEnd'):
        mask=simple&m['masks'][tag]
        if not mask.any():continue
        avg,count=draws26(m,P[mask])
        x=avg(perf[mask]);row=dict(scope=tag,**count,bothCorrect=int((hits[i]&hits[j]&mask).sum()))
        for k in ('chars','lexical','hidden','combined'):ci21(row,k,x[:,mo.index(k)])
        ci21(row,'gain',x[:,mo.index('combined')]-x[:,mo.index('lexical')])
        ci21(row,'cross',avg(a['cross'][mask])/avg(a['den'][mask]))
        for k,V in enumerate(loss):
            X=avg(V[mask]);R=1-X/X[:,0,None]
            ci21(row,'residual'+str(k),R[:,4]);ci21(row,'timeline'+str(k),R[:,-1])
        rows.append(row)
    log('conditioned pair stats',2,3)
    G=np.load(W27/'local/panel.npz');bad=G['truth'][:,untouched]>.1
    out={k:int((v[:,untouched]==1).all((0,2)).sum()) for k,v in cols.items()}
    archive20(X27,untouched=untouched)
    log('kept full bank',3,3)
    return dict(coverage=counts,n=int(untouched.sum()),correct=int(hits[untouched].sum()),identity=out,
        warnings=int(bad.sum()),recallHits=int(((G['ridge33'][:,untouched]>.10)&bad).sum()),
        limit='Post hoc. Remove any overlap of species with four earlier flower archives. Full candidate catalogs remain intact to prevent artificial gain. Earlier exposures beyond the enumerated catalogs, or model pretraining, not ruled out.'),cases,rows
if __name__=='__main__':
    stage27(X27,exposure27,'Post hoc exclusion after P4515 provenance flag. Check exact ids and codes in P4476/P4477 natural, P4478 fresh and sentence. Full distractor catalog remains unchanged. Do not refit or rerank.',[E27,Y27,W27,V27,I27,B27],['p4527_mechanism.py','p4527_expansion.py','p4527_behavior.py','p4527_capture.py'])

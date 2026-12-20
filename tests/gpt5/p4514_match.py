"""Two-candidate matching within each genus. Removing card family covariance is label-free."""
from p4514_base import *
MATCH=BASE14/'match'
SITES14=['name','part','end','partDifference','endDifference']
SPEC=dict(question='Match two scientific names with two common names within a genus and exact flower reference. P4510 checked separate nearest-neighbor choices on two frames. A forced 2x2 joint assignment and a covariance control test weaker distributed alignment on all three frames. All exposed; assignment is easier than unconstrained retrieval.',
    algorithm='Compare alignment of A minus B in the two name registers. Unit-normalize each contrast, ties count .5. Raw full-vector inner product and nuisance-suppressed metric (I+Z.T@Z)^-1 where Z stacks both unit contrasts on other-family card only, excluding all members of each test family; independent of correct orientation. No label fitting. Stem last name token, flower part and terminal, flower minus fruit at both sites. All hs0..40. Baselines length, trigram count, token bag and static mean embedding.',
    decision='A direction candidate requires accuracy >=.60 on each of 3 frames, all >=.05 and paired family lower>0 above all four lexical controls, >=.55 on clean no cross-register token overlap & lengths within 1 and on 17 stable dyads separately. Require three consecutive layers at same site/metric, plus one-sided maximum sign-flip p<.05 across 410 three-frame average tests. 10000 synchronized family orientation flips seed4514. Exchangeability is a diagnostic assumption only; not proof of entity identity. CPU target <72 MiB.')
def contrast(X):
    # X frame, genus, species, name, coordinate
    return units14((X[:,:,0]-X[:,:,1]).astype('f'))
def inner(Z):
    return np.einsum('fgd,fgd->fg',Z[:,:,0],Z[:,:,1],dtype=float)
def whitener(z,f):
    a=z.reshape(510,-1);b=a[:170]
    raw=(a@b.T).astype(float)
    M=np.linalg.inv(np.eye(170)+raw[:170])
    T=raw@M
    ans=inner(z)-np.einsum('fgd,fgd->fg',T.reshape(3,85,2,170)[:,:,0],raw.reshape(3,85,2,170)[:,:,1])
    for g in np.unique(f):
        j=np.flatnonzero(f==g)
        ix=(2*j[:,None]+np.arange(2)).ravel()
        corr=T.reshape(3,85,2,170)[:,j][:,:,:,ix]
        ans[:,j]+=np.einsum('fgd,fgd->fg',corr[:,:,0]@np.linalg.inv(M[np.ix_(ix,ix)]),corr[:,:,1])
    return ans
def signs(x):return np.where(abs(x)<1e-8,0,np.sign(x))
def measures(g,q):
    data=spell14(g)
    data['meanEmbedding']=f64(load_trace(0)['name']).reshape(2,85,2,2,2,-1)[0,:,0]
    return {k:inner(contrast(x[None]))[0] for k,x in data.items()}
def evaluate_match(q,log):
    g=grid14(q);f=fam(q);_,_,known=baseline14(q)
    stable=known.all(1);conf=g['clean']&g['noShare']&g['balanced']
    baseline=measures(g,q);labels=list(baseline)
    base=np.stack([signs(v) for v in baseline.values()])
    out=[];values=[]
    for l in range(41):
        quota(MATCH);last,p,e=field14(l)
        need(np.array_equal(last[:,:,0],last[:,:,1]),'causal')
        if l==0:need(np.array_equal(last[0],last[2]) and np.array_equal(last[0],last[1]),'embedding')
        for site,x in zip(SITES14,[last[:,:,0],p[:,:,0],e[:,:,0],p[:,:,0]-p[:,:,1],e[:,:,0]-e[:,:,1]]):
            z=contrast(x)
            for metric,a in [('raw',inner(z)),('cov',whitener(z,f))]:
                out.append((l,site,metric));values.append(a)
        if l%4==0:log('hs'+str(l),l+1,43)
    vals=np.stack(values)
    sig=signs(vals);tot=sig.mean(1)
    _,idx=np.unique(f,return_inverse=True)
    flips=np.random.default_rng(4514).choice([-1.,1.],size=(10000,len(set(f))))
    null=(flips[:,idx]@tot.T/85).max(1)
    pv=(1+(null[:,None]>=tot.mean(1)[None]-1e-12).sum(0))/10001
    log('null',42,43)
    report={};cases=[];rows=[];weight=draw14(f);weight/=weight.sum(1,keepdims=True)
    for i,(l,site,metric) in enumerate(out):
        key=site+'_'+metric+'_'+str(l);acc=.5+sig[i]*.5
        gains=(weight@(sig[i,:,None]-base[None]).reshape(-1,85).T)*.5
        lb=np.quantile(gains[1:],.025,axis=0)
        matched=acc.mean(1);sub=acc[:,conf].mean(1);valid=acc[:,stable].mean(1)
        good=bool(matched.min()>=.6 and valid.min()>=.55 and sub.min()>=.55 and pv[i]<.05 and
             gains[0].min()>=.05 and lb.min()>0)
        report[key]=dict(acc=matched.tolist(),controlled=sub.tolist(),stable=valid.tolist(),maxP=float(pv[i]),
          meanCos=vals[i].mean(1).tolist(),gain=gains[0].reshape(3,-1).tolist(),lower=lb.reshape(3,-1).tolist(),passed=good)
        rows.append(dict(layer=l,site=site,metric=metric,card=matched[0],profile=matched[1],botany=matched[2],
            avg=matched.mean(),minClean=sub.min(),minStable=valid.min(),p=pv[i],minGain=gains[0].min(),minLow=lb.min(),passed=good))
        for r in range(85):
            cases.append(dict(case=key+'_'+str(r),family=f[r],genus=g['terms'][4*r]['genus'],stable=bool(stable[r]),
                clean=bool(conf[r]),card=vals[i,0,r],profile=vals[i,1,r],botany=vals[i,2,r],
                **{k:baseline[k][r] for k in labels}))
    streak=[site+'_'+k+'_'+str(l) for l in range(39) for site in SITES14 for k in ['raw','cov']
               if all(report[site+'_'+k+'_'+str(j)]['passed'] for j in range(l,l+3))]
    log('done',43,43)
    return dict(report=report,controls=labels,baselines={k:float((.5+signs(x)*.5).mean()) for k,x in baseline.items()},
        clean=int(conf.sum()),stable=int(stable.sum()),streak=streak),cases,rows
if __name__=='__main__':stage14(MATCH,evaluate_match,SPEC)

"""Post hoc. Check a change in the cross-name product across cohorts, preserving clusters."""
import p4524_base
from p4527_behavior import *
L27=R27/'origin'
def terms27(z,p):
    d=z[p[:,0]]-z[p[:,1]]
    return np.stack([(d*d).mean((1,2,3)),(d[:,0]*d[:,1,::-1]).mean((1,2))],1)
def drop27(z):
    keep=np.array([k not in ('white','yellow')for k in inv.HUES])
    u=np.zeros_like(z);u[...,keep]=clr26(z[...,keep])
    return u
def perm27(m,z,mask):
    # Keep only whole admissible subgroups where ANY permutation of the common register is token-safe.
    rng=np.random.default_rng(4527);genera=[];values=np.zeros(4097);den=0.;n=0
    for g,idx in bygen17(m,np.unique(m['pairs'][mask]).tolist()):
        k=len(idx)
        if k<2:continue
        if set(t for i in idx for t in m['seq'][i][0])&set(t for i in idx for t in m['seq'][i][1]):continue
        y=z[idx]-z[idx].mean(0)
        S=y[:,0].reshape(k,-1);T=y[:,1,::-1].reshape(k,-1)
        shuffle=np.vstack([np.arange(k),rng.random((4096,k)).argsort(1)])
        values+=(S@T.T)[np.arange(k),shuffle].sum(1)*2/(k-1)
        den+=np.sum(y*y)/(k-1);genera.append(g);n+=k
    values/=den
    return dict(genera=len(genera),n=n,families=len({v[0]for v in genera}),C=float(values[0]),
        p=float((values>=values[0]-1e-12).mean()),nullMean=float(values[1:].mean())),values
def origin27(q,log):
    controls={};rows=[];report={};cases=[];data={};A=[]
    for a,label in enumerate(('old','fresh')):
        m=bundle27(label);z,_=obs27(m,q)
        mask=m['masks']['clean'];p=m['pairs'][mask];groups=groups20(m,p)
        v=terms27(z,p);u=drop27(z)
        need(np.max(abs(terms27(z-u,p)+terms27(u,p)-v))<1e-10,'orthogonal')
        controls[label],data[label+'_null']=perm27(m,z,mask)
        fam=np.array([k[0]for k,_ in groups])
        genus=np.array([k[1]for k,_ in groups])
        def groupavg(Y):return np.array([Y[ids].mean(0) for g,ids in groups])
        vals=groupavg(v);A.append((fam,genus,vals))
        B=draw14(fam);B/=B.sum(1,keepdims=True);tot=B@vals
        methods={'all':v,'noWhiteYellow':terms27(u,p),'whiteYellow':terms27(z-u,p),'unit':terms27(unit23(z),p)}
        for k,V in methods.items():
            e,c=(B@groupavg(V)).T
            row=dict(panel=label,method=k,genera=len(groups),families=len(set(fam)))
            for name,O in [('C',c/e),('contribution',c/tot[:,0]),('energy',e/tot[:,0])]:ci21(row,name,O)
            rows.append(row)
        data[label+'_groups']=vals
        deleted=[]
        for f in sorted(set(fam)):
            U=vals[fam!=f].sum(0);loo=float(U[1]/U[0]);deleted.append(loo)
            cases.append(dict(panel=label,family=f,genera=int((fam==f).sum()),without=loo,change=loo-rows[-4]['C']))
        score=vals[:,1]/vals[:,0]
        d=dict(minLOO=min(deleted),maxLOO=max(deleted),positive=int((score>0).sum()),median=float(np.median(score)))
        ci21(d,'equalGenusC',B@score)
        report[label]=d;log(label,a+1,3)
    # Compare family averages and exact genus matches. Neither panel is a population sample.
    pairs={}
    for scope in ['family','genus']:
        mapped=[]
        for fam,genus,vals in A:
            h=defaultdict(list)
            for f,g,v in zip(fam,genus,vals):h[(f,g if scope=='genus'else '')].append(v)
            mapped.append({k:np.mean(r,0)for k,r in h.items()})
        keys=sorted(set(mapped[0])&set(mapped[1]))
        if not keys:continue
        W=draw14([k[0]for k in keys])
        def ratio(r):
            x,y=(W@np.stack([r[k]for k in keys])).T;return y/x
        s,t=map(ratio,mapped)
        res=dict(groups=len(keys),families=len({k[0]for k in keys}))
        for k,x in [('old',s),('fresh',t),('difference',t-s)]:ci21(res,k,x)
        pairs[scope]=res
    archive20(L27,**data);log('paired',3,3)
    return dict(robust=report,paired=pairs,permutation=controls,
        limit='Descriptive response covariance only. Comparison of cohorts confounds sources, genera and selection. Remove centered white and yellow axes jointly by re-centering remaining nine scores. Unit normalization uses a different denominator. Permutation conditional on genera with no forbidden assignment.'),cases,rows
if __name__=='__main__':
    stage27(L27,origin27,'Post hoc discrepancy with P4526. Restrict both panels to clean common names with no cross-species token overlap. Whole family deletions, genus-normalized ratios, same family and genus intersections. Remove span of centered white/yellow indicators, compare unit normalization. Within whole genera lacking any cross-name token overlap shuffle alias blocks 4096 times, no permutation on spelling-conditioned subsets. No tuning.',[V27,I27],['p4527_capture.py','p4527_mechanism.py','p4527_behavior.py'])

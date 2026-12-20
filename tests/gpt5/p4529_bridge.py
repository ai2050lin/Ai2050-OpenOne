"""Cost of converting pairwise name matching to individual choices across two scientific registers."""
import p4524_base
from p4529_base import *
B29=R29/'bridge'
def bridge29(q,log):
    r,m=samples29();T=panel28(T29);a=layout16()
    r=r[:164];n=len(r);ii=np.arange(n);i,j=T['pairs'].T
    # Every row competes against the same common-name alternatives; all exposure labels enter scoring only.
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    words=[[v[h]for h in ['taxon','historical','common']]for v in r]
    S=np.array(words)
    def token(s):return tuple(tok.encode(str(s),add_special_tokens=False).ids)
    def char(s):return grams24(s.lower())
    Y={}
    for key,encode in [('chars',char),('tokens',token)]:
        M=binary24([encode(t)for t in S[:,:2].ravel()],[encode(t)for t in S[:,2]]).reshape(n,2,n).transpose(1,0,2)
        Y[key]=np.repeat(M[:,None],2,1)
    for label,l,p in [('name12',12,0),('answer7',7,3),('answer27',27,3),('answer33',33,3),('answer34',34,3),('boundary34',34,2)]:
        A=unit23(B17(slice26(a,m['slots'][:164].ravel(),l)[:,p]).astype(float).reshape(n,3,2,-1))
        X=A[:,:2].transpose(1,2,0,3);V=A[:,2,::-1].transpose(1,0,2)
        Y[label]=X@V.transpose(0,2,1)
        if l==34 and p==3:
            Q=panel28(C28)['bases'][0]
            Y['residual34']=Y[label]-(X@Q)@(V@Q).transpose(0,2,1)
        log(label,len(Y),10)
    data=dict(pairs=T['pairs']);cases=[];summary=[]
    same=T['same'];clean=T['clean'];allright=m['six'][i]&m['six'][j]
    groups=dict(all=i==i,same=same,different=~same,clean=clean,sameClean=clean&same,differentClean=clean&~same)
    for key,M in Y.items():
        # Positive p means row A prefers A, positive q means row B prefers B.
        p0=M[:,:,i,i]-M[:,:,i,j];q0=M[:,:,j,j]-M[:,:,j,i]
        joint=p0+q0
        if key in ('answer34','residual34'):
            need(abs(joint.transpose(2,0,1)-T['edges'][34,3,int(key=='residual34')]).max()<1.e-10,'anchor')
        # One per-pair offset t added to column A. p+t > eps and q-t > eps.
        eps=1.e-7
        lower=eps-p0.min((0,1));upper=q0.min((0,1))-eps
        pair=(joint>eps).all((0,1))
        byOrder=(p0.min(0)+q0.min(0)>2*eps).all(0)
        universal=lower<upper
        plain=(p0>eps).all((0,1))&(q0>eps).all((0,1))
        need((~plain|universal).all()and(~universal|byOrder).all()and(~byOrder|pair).all(),'nested')
        data[key]=np.stack([p0,q0])
        for k,(u,v) in enumerate(zip(i,j)):
            cases.append(dict(method=key,index=k,A=r[u]['code'],B=r[v]['code'],family=r[u]['family'],genus=r[u]['genus'],
                same=same[k],clean=clean[k],allAnswers=allright[k],assignment=pair[k],perOrder=byOrder[k],
                commonBias=universal[k],raw=plain[k],lower=lower[k],upper=upper[k],
                minA=p0[:,:,k].min(),minB=q0[:,:,k].min(),minTotal=joint[:,:,k].min()))
        for name,t in groups.items():
            if not t.any():continue
            f=[r[k]['family']for k in i[t]];g=[r[k]['genus']for k in i[t]]
            weights=draw14(f)/np.array([g.count(s)for s in g])[None,:];weights/=weights.sum(1,keepdims=True)
            stats=dict(method=key,pool=name,n=int(t.sum()),genera=len(set(g)),families=len(set(f)),
                 current=int((joint[0,:,t]>eps).all(1).sum()),historical=int((joint[1,:,t]>eps).all(1).sum()),
                 assignment=int(pair[t].sum()),perOrder=int(byOrder[t].sum()),commonBias=int(universal[t].sum()),
                 raw=int(plain[t].sum()),allAnswers=int(allright[t].sum()),jointAnswers=int((allright[t]&plain[t]).sum()))
            for label,y in [('pairedRate',pair),('explicitRate',plain),('biasRate',universal)]:
                ci21(stats,label,weights@y[t])
            summary.append(stats)
    archive20(B29,**data);log('checks',10,10)
    return dict(limit='Query scientific to common only. Each rival fixed in pair. Even separate oracle offsets per pair may be mutually incompatible in the full catalog, never used as learned predictors. Compare exact thresholds and count each pair once. CI equal-genus family resampling, 4000. Opposite orders only. Post hoc on seen pairs.'),cases,summary
if __name__=='__main__':
    stage29(B29,bridge29,'Post hoc. For each pair and method compare simultaneous correct assignments vs existence of just one column shift per order, one across all orders, and no shift giving both rows a strict win across current and historical. Fixed native hs34 and controls, all common options. Intersect with true 12-answer behavior. No threshold selection or deployment.',[T29,M29])

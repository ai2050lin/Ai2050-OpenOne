"""Actual unprompted flower outputs as privileged controls for identity inference."""
import itertools,math
from collections import Counter
import p4524_base
from p4533_forecast import *
C33=R33/'profiles'
def gap33(v,g):
    idx=np.arange(len(g));own=v[idx,:,g]
    z=v.copy();z[idx,:,g]=-np.inf
    return (own-z.max(2)).min(1)
def permprofile33(P,T,groups):
    # Both orders linked, all pairs from each block share one permutation.
    dist=Counter({0:1});observed=0
    for block in groups:
        ix,iy=np.triu_indices(len(block),1)
        orders=np.asarray(list(itertools.permutations(block)))
        delta=P[orders[0,ix]]-P[orders[0,iy]]
        raw=T[orders[:,ix]]-T[orders[:,iy]]
        ok=((delta[None]*raw).sum(3)>1e-7).all(2)
        observed+=int(ok[0].sum())
        C=Counter(ok.sum(1).tolist());nxt=Counter()
        for a,x in dist.items():
            for b,y in C.items():nxt[a+b]+=x*y
        dist=nxt
    extreme=sum(v for k,v in dist.items()if k>=observed)
    return observed,sum(dist.values()),extreme
def profiles33(q,log):
    m=panel28(M33);a,_=panels33(m,'development');i,b=panels33(m,'evaluation')
    r,p=samples29();g=p['gold'][i];W=family33(i)
    v=p['obs'][:164,:,:,:11].astype(float)
    z=v-v.mean(3,keepdims=True);S=panel28(E33)['evaluationPositive'][:,:,1]
    families={};pairs=[]
    for h,t in enumerate(i):
        families.setdefault((m['gen'][t],int(g[h])),[]).append(h)
        pairs.extend([(h,y)for y in range(h+1,len(i))if m['gen'][t]==m['gen'][i[y]]])
    groups=[v0 for v0 in families.values()if len(v0)>1]
    l,d=np.array(pairs).T;same=g[l]==g[d]
    need(len(l)==103 and same.sum()==41,'same')
    c=panel28(M32);cut=c['offsets'];tokens=c['tokens'];u=m['u']
    def st(x):return set(tokens[cut[x]:cut[x+1]])
    rows=[];cases=[];pan={};summary=[]
    for k in range(3):
        a0,a1=np.delete(np.arange(3),k)
        clean=np.array([not (st(u[k,x,0])|st(u[k,y,0]))&(st(u[a0,x,0])|st(u[a1,x,0])|st(u[a0,y,0])|st(u[a1,y,0]))
                        for x,y in zip(i[l],i[d])])
        ref=np.concatenate([z[:,a0],z[:,a1]],axis=2)
        train=ref[a].reshape(-1,22);test=ref[i].reshape(-1,22)
        Y=z[a,k].reshape(-1,11)
        fit,beta=ridge33(train,Y,test)
        Q=dict(average=.5*(z[i,a0]+z[i,a1]),ridge=fit.reshape(len(i),2,11))
        pan['beta'+str(k)]=beta
        target=z[i,k];truth=gap33(target,g)
        need(np.max(abs(truth-S[k]))<1e-10,'outcome')
        base=abs(np.median(gap33(z[a,k],p['gold'][a]))-truth)
        for name,pred in Q.items():
            loss=abs(pred-target).mean((1,2));err=abs(gap33(pred,g)-truth)
            top=(pred.argmax(2)==target.argmax(2)).all(1)
            H=((pred[l]-pred[d])*(target[l]-target[d])).sum(2)
            ok=(H>1e-7).all(1)
            win,n,extreme=permprofile33(pred,target,groups)
            need(int(ok[same].sum())==win and n==7644119040,'exact')
            pan[name+str(k)]=pred
            row=dict(method=name,k=k,n=len(i),maeVector=float(loss.mean()),topBoth=int(top.sum()),baseline=float(base.mean()),
                     pairs=len(pairs),sameHit=win,noTokenSame=int((clean&same).sum()),noTokenHit=int((clean&same&ok).sum()),
                     differentHit=int((~same&ok).sum()),space=n,tail=extreme,p=extreme/n,adj6=min(1.,6*extreme/n))
            ci21(row,'gapMAE',W@err);ci21(row,'gapGain',1-(W@err)/(W@base))
            rows.append(row)
            for h,(x,y)in enumerate(zip(l,d)):
                cases.append(dict(method=name,k=k,code=r[i[x]]['code'],other=r[i[y]]['code'],same=bool(same[h]),
                     clean=bool(clean[h]),order1=H[h,0],order2=H[h,1],ok=bool(ok[h])))
        log(ROLE32[k],k+1,3)
    for name in ['average','ridge']:
        mae=np.stack([abs(gap33(pan[name+str(k)],g)-S[k])for k in range(3)]).mean(0)
        base=np.mean([abs(np.median(gap33(z[a,k],p['gold'][a]))-S[k])for k in range(3)],axis=0)
        row=dict(method=name);ci21(row,'mae',W@mae);ci21(row,'gain',1-(W@mae)/(W@base))
        summary.append(row)
    archive20(C33,**pan)
    return dict(unseen=summary,limit='Post hoc stronger control: actual 11-way group scores under the other two target names. No gold until evaluation. Match predicted vs held differences in both orders; within genus and same registered color exact test for each held role. These are observed model responses, not weight edits or the first-token success definition.'),cases,rows
if __name__=='__main__':
    stage33(C33,profiles33,'Can real output profiles carry identity across aliases? Take mean or dev ridge (10) of the two visible centered 11-vectors by prompt order. Report held worst-order margin MAE vs dev median, two-order paired assignment by signed dot product and exact label permutations in 13 genus-color blocks. Six-test correction. No promotion.',[M33,E33,S33],['p4533_forecast.py','p4533_surfaces.py'])

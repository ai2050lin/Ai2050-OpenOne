"""Recompute identity metrics from raw support scores and verify exact null totals."""
import p4524_base
from p4532_samecolor import *
from p4532_forecast import N32
def audit32():
    print(parent.now(),'validate',flush=True)
    q=prior32()
    roots=[M32,T32,S32,C32,F32,P32,B32,N32,U32,D32]
    stages={d.name:check32(d)for d in roots}
    for d in roots:
        plan=read(d/'offline_plan.json')
        need(plan['snapshot']==q['snapshot']and plan['design']==q['design']and all(stages[k]==h for k,h in plan['inputs'].items()),'parents')
    m=panel28(M32);u=m['indices'];r,meta=samples29()
    ids,cols=sides31(m)['evaluation']
    x=panel28(C32)['best_original'];fair=[];follow=[];sample={}
    for i in ids:
        scores=1/(1+np.exp(-x[:,i,:,i,:].min(-1)))
        if r[i]['code']in ['JAMU2','JAOF']:sample[r[i]['code']]=scores.T.tolist()
        follow.append(all(scores[k,k]+1e-7<np.delete(scores[k],k).min()for k in range(3)))
        fair.append(np.diag(scores).argmin())
    counts=np.bincount(fair,minlength=3).tolist()
    need(counts==[0,5,70]and sum(follow)==74,'rotations')
    # Scalar double-precision check on BF16 slices. Include exact, masked, and cross aliases.
    T=panel28(T32);errors=[];off=m['offsets'];tok=m['tokens']
    rng=np.random.default_rng(45321);anchors=np.r_[u[:,61:63].ravel(),rng.choice(u.ravel(),60)]
    queries=np.r_[u[::-1,62:60:-1].ravel(),anchors[-12:],rng.choice(8208,48)]
    for l in (0,12,20):
        X=arr31('span'+str(l));mu=T['mu'+str(l)]
        def one(t):
            sl=slice(off[t],off[t+1]);v=B17(X[sl]).astype(float)
            v=v/np.linalg.norm(v,axis=1)[:,None]-mu
            return v/np.linalg.norm(v,axis=1)[:,None],tok[sl]
        for pref in ('late','masked'):
            A=T[pref+str(l)].reshape(-1,8208)
            for g,h in zip(anchors,queries):
                v,a=one(g);w,b=one(h);d=v@w.T
                good=a[:,None]!=b if pref=='masked'else np.ones(d.shape,bool)
                def directed(Y,mask):return np.mean([y[c].max()if c.any()else 0. for y,c in zip(Y,mask)])
                val=.5*(directed(d,good)+directed(d.T,good.T))
                errors.append(abs(val-A[np.flatnonzero(u.ravel()==g)[0],h]))
    need(max(errors)<3e-6,'cosine')
    print(parent.now(),'scalar',max(errors),flush=True)
    F=panel28(F32);P=panel28(P32);B=panel28(B32);W=panel28(U32)
    n=len(ids);I=np.arange(n);i,j=W['ii'],W['jj'];summary={};drift=[]
    alloc=W['order'];need(np.array_equal(alloc[0],np.arange(164))and np.all(np.sort(alloc,axis=1)==np.arange(164)),'permutations')
    for g in np.unique(np.r_[i,j]):
        need(all((r[g]['family'],r[g]['genus'])==(r[h]['family'],r[h]['genus'])for h in np.unique(alloc[:,g])),'block')
    for key in METHODS32:
        V=F[key];raw=P['evaluation_'+key]
        for k in range(3):
            z=fold32(m,ids,cols,k)
            need(not np.intersect1d(z,u[np.arange(3)!=k]).size,'references')
            L=V[k][np.ix_(ids,z)]
            e=np.exp(L);S=e/(1+e.sum(0));o=m['owner'][z]
            target=S[:,:2*n].reshape(n,n,2)[I,I].min(1)
            grid=L[:,:2*n].reshape(n,n,2).copy()
            first=grid[I,I].copy();grid[I,I]=-np.inf
            rank=np.all(first>grid.max(0)+1e-7,axis=1)
            minpos=[s[o==a].min()for s,a in zip(S,ids)]
            maxneg=[s[o!=a].max()for s,a in zip(S,ids)]
            drift.append(float(np.max(abs(raw[:,k]-np.stack([minpos,maxneg,target,rank])))))
        low=raw[0].min(0);high=raw[1].max(0)
        summary[key]=[int(raw[3].all(0).sum()),int((low>high+1e-7).sum()),int(((low>=.5)&(high<=.1)).sum())]
        gap=V[2,i][:,u[2]]-V[2,j][:,u[2]]
        for rep in (0,1,701,8192):
            p=alloc[rep];a=gap[np.arange(len(i)),p[i]];b=gap[np.arange(len(i)),p[j]]
            need(np.array_equal(np.all((a>1e-7)&(b< -1e-7),axis=1),W[key][rep]),'swaps')
    need(max(drift)<1e-10 and summary['align']==[6,0,0]and not any(x[1]for x in summary.values()),'protection')
    D=panel28(D32)
    for row in readcsv16(D32,'pairs.csv'):
        h,c,t,w=D[row['method']].T
        score=h/41 if row['group']=='same'else c/t
        need(w.sum()==int(row['space'])and int(w[score>=int(row['paired'])/int(row['n'])].sum())==int(row['extreme']),'tails')
    actual=meta['obs'][:164,:,:,:11];A=panel28(N32);gold=meta['gold'][:164]
    for t in ids:
        m0=actual[t,:,:,gold[t]].astype(float)-np.delete(actual[t],gold[t],axis=-1).max(-1)
        need(np.array_equal(m0.min(1),A['margin'][t]),'natural')
    info=dict(phase=4532,scope=MODE15,receipt=None,parent=HASH32,stages=stages,snapshot=q['snapshot']['model_snapshot'],
      code={f.name:file_sha(f)for f in sorted(HERE.glob('p4532_*.py'))},
      checks=dict(follow=int(sum(follow)),fair=counts,cosines=len(errors),maxError=float(max(errors)),softmaxError=max(drift),
          summary=summary,fields=['primaryRank','ordered','passGate'],example=sample,rows='query',columns='omitted',roles=ROLE32),
      limit='Same machine readback and numerical audit of exposed data, no intervention, center submission or new validation.')
    path=R32/'audit.json';emit28(path,info)
    print(parent.now(),file_sha(path),summary,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit32()

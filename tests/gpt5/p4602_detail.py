"""Descriptive error ledger, including the norm required for a supervised margin contrast."""
from p4602_score import *
import csv
def detail():
    check_write(D,50*2**20)
    pairs=material62()['pairs']
    stored=np.load(D/'relative.npz');delta=stored['delta']
    q=np.load(D/'plan.npz')
    x=dict(np.load(D/'forecast.npz'));K=np.load(D/'grad1/local/kernel.npy').astype(float)
    clean=np.load(D/'diagnosis.npz')['clean'];cost=[];oracle=[]
    for W in K:
        case=[];r=[]
        for idx in perm:
            M=W[np.ix_(idx,idx)]
            # Exact Gram identity for norm bounds. FP32 reductions differ slightly by order.
            need(np.linalg.norm(M-M.T)/np.linalg.norm(M)<1e-6,'Gram asymmetry')
            M=(M+M.T)/2
            # Enforce the four original protection requirements exactly to first order.
            I=[2,6,7,8]
            S=M-M[:,I]@np.linalg.solve(M[np.ix_(I,I)],M[I])
            v=np.zeros(16);v[[3,4,9,10]]=[.5,.5,-.5,-.5]
            gap0=.5*(v@S[:,0])/S[0,0]
            extra=v@S@v-(v@S[:,0])**2/S[0,0]
            b0=.25/S[0,0]
            b1=b0+(.5-gap0)**2/extra
            H=np.stack([np.eye(16)[0],v],0)
            need(extra>0 and abs(np.array([.5,.5])@np.linalg.solve(H@S@H.T,[.5,.5])/b1-1)<1e-6,'energy')
            case.append(np.sqrt(b1/b0));r.append(gap0)
        cost.append(case);oracle.append(r)
    cost=np.array(cost);oracle=np.array(oracle)
    actual=gap(delta[2]);Y=gap(q['oracle'][2])
    candidates={k:gap(z[2])for k,z in x.items()}
    with (D/'forecasts.csv').open('w',encoding='utf8',newline='')as out:
        w=csv.writer(out)
        w.writerow(['pair','group','family','teacher','receiverAlias','neighborAlias','tokensDisjoint',*candidates,'gradient','real','normExtraRatio'])
        for i,p in enumerate(pairs):
            for j in range(2):
                s,t0=p['ab'][::1-2*j]
                w.writerow([i,p['group'],p['family'],s['names'][0],s['names'][1],t0['names'][1],int(clean[i,j]),*[z[i,j]for z in candidates.values()],Y[i,j],actual[i,j],cost[i,j]])
    strong_scores=np.stack([rel(s) for s in np.load(D/'reload1/local/scores.npy')[6:]])
    gold,new=[np.array([p[k]for p in pairs])for k in ['gold','new']]
    ix=np.arange(len(pairs))
    stats={}
    for g in [85,98]:
        F=Families(pairs,g)
        ok=clean.all(-1)
        def subset(y):
            return float(np.mean([y[k&ok].mean()for k in F.idx if (k&ok).any()]))
        def avg(v):return F.avg(v)
        a=avg((actual-Y)**2)
        xtra=[9,10,14,15]
        out=dict(cleanPairs=int((ok&F.on).sum()),cleanGap=subset(actual),cleanMSEhs8=subset((actual-candidates['hs8'])**2),
            cleanMSEzero=subset(actual**2),ratio=avg(cost),medianPair=float(np.median(cost[F.on])),exactGap=avg(oracle),
            rmse=float(np.sqrt(a)),aliasBothPositive=int((actual[F.on]>0).all(1).sum()),
            signPositive=avg(actual>0),slope=avg(Y*actual)/avg(Y**2))
        for j,name in enumerate(arms):
            y=delta[j];w=q['oracle'][j]
            out[name]=dict(relativeRMSE=float(np.sqrt(avg((y-w)**2)/avg(w**2))),
                normalizedDrift=avg(abs(y[...,xtra]))/avg(abs(y[...,0])),
                normalizedGap=avg(gap(y))/avg(y[...,0]),gapPositive=avg(gap(y)>0),
                gapMAE=avg(abs(gap(y)-gap(w))),earlierDrift=avg(abs(y[...,[9,10]])),newDrift=avg(abs(y[...,[14,15]])))
            if j>=6:
                z=strong_scores[j-6]
                higher=z[ix,:,:,new]>z[ix,:,:,gold]
                wins=z.argmax(-1)==new[:,None,None]
                other=(z.argmax(-1)!=gold[:,None,None])&~wins
                out[name]['competitors']={role:dict(beatsOld=int(higher[F.on,:,k].sum()),
                    wins=int(wins[F.on,:,k].sum()),thirdWins=int(other[F.on,:,k].sum()),
                    overtaken=int((higher&other)[F.on,:,k].sum()))
                    for k,role in [(0,'teach'),(3,'alias'),(4,'aliasRewrite'),(6,'neighbor')]}
        stats[str(g)]=out
    save(D/'detail.json',stats)
if __name__=='__main__':detail()

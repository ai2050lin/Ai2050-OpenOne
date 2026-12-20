"""Same number accepted. Entire family re-sampling includes threshold selection and ties."""
from p4487_common import *
ROOT=BASE/'coverage';D=ROOT/'local';PF=ROOT/'preflight.json'
def design():
    return study(__file__,'coverage','等量放行下的异名扰动风险',
        '在相同放行数下，全词表预报比首二名局部预报少漏掉颜色首选变化。',
        '仅复用 P4486 的同色整段异名扰动。比较首二名原差、预报差、全词表预报，科重采样时重算接受阈值。',
        'Retrospective only, 516/680 primary from P4486, plus 340 and 567. Predicted same class ranks '
        'above changed, break ties by within-side vocabulary margin, exact ties fractional. Same first '
        '11-way assignment or unclassified. Miss reduction >=.02 lower>0 vs both controls on 516/680. '
        'Report any one accepted change per genus, and complete dyad exposure separately. Cluster bootstrap '
        '4000 seed4475, threshold recalculated. No editing. CPU 600s.',getgrid(),dict(n=[516,340,567]),
        boundary='P4486 alias reversal experiment full, 85 same-reference genera NP only')
def prior():parent_check()
def run(q,s):save(D/'source.json',dict(q=digest(q),reference=REF))
def weights(v,m):
    threshold=np.sort(v)[-m];tied=v==threshold
    return (v>threshold)+tied*((m-(v>threshold).sum())/tied.sum())
def rate(v,event,draws,frac):
    order=np.argsort(-v,kind='stable');arr=v[order]
    i=np.r_[0,np.where(np.diff(arr)!=0)[0]+1]
    totals=np.add.reduceat(draws[:,order],i,1)
    fail=np.add.reduceat((draws*event)[:,order],i,1)
    tgt=draws.sum(1,keepdims=True)*frac
    r=np.clip(tgt-(totals.cumsum(1)-totals),0,totals)
    return (fail*r/np.maximum(totals,1)).sum(1)/tgt[:,0]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=logger(D,600) if first else lambda *a:None
    log('load',0,4)
    sl=slice(DEV,DEV+HOLD)
    raw=np.load(eff.D/'scores.npy')[sl];f=np.load(ctx.D/'context.npz')['raw'][sl,0]
    pick=lambda v:b.color(v,q)
    orig=pick(raw[:,0]);y=orig!=pick(raw[:,eff.idx('full')])
    guard=pick(f)==orig
    dy=risk.forecast(np.load(tan.D/'pred.npz'),'full','dy')[sl,-1]
    margin=raw[:,0,13]-raw[:,0,14]
    scores=dict(clean=margin,local=margin+dy,vocab=np.where(guard,1.,-1.)*(1.+f[:,13]-f[:,14]))
    need(int(y.sum())==170 and guard.sum()==516 and (guard&y).sum()==11,'P4486')
    families,iv=np.unique(getfam(q),return_inverse=True);sz=len(families)
    bootstrap=np.random.default_rng(4475).integers(sz,size=(4000,sz))
    count=np.eye(sz,dtype=np.int16)[bootstrap].sum(1,dtype=np.int16)
    draws=np.repeat(np.concatenate([np.ones((1,sz)),count])[:,iv],8,axis=1)
    rep={};ws={}
    for j,m in enumerate([516,340,567]):
        rates={k:rate(v,y,draws,m/HOLD) for k,v in scores.items()}
        gain={k:risk.pack(rates[k]-rates['vocab']) for k in ['clean','local']}
        r={};log('limit'+str(m),1+j,4)
        for k,v in scores.items():
            w=weights(v,m);ws[k+str(m)]=w
            need(np.isclose(w@y,rates[k][0]*m) and np.isclose(w.sum(),m),'ties')
            complete=w.reshape(-1,8).min(1)==1
            r[k]=dict(missed=float(w@y),rate=risk.pack(rates[k]),complete=int(complete.sum()),
                damaged_complete=int((complete&y.reshape(-1,8).any(1)).sum()),
                genera_with_risk=int(((w*y).reshape(-1,8).sum(1)>0).sum()),fractional=int(((w>0)&(w<1)).sum()))
        rep[str(m)]=dict(arms=r,gain=gain,passed=all(v[0]>=.02 and v[1]>0 for v in gain.values()))
    rows=[dict(id=v['case_id'],event=int(y[i]),family=v['family'],genus=v['genus'],
          **{k:float(x[i]) for k,x in {**ws,**scores}.items()}) for i,v in enumerate(both(q)[sl])]
    log('end',4,4)
    return rep,rows,[]
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)

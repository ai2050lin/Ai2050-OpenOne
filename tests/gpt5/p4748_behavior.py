"""Post hoc candidate decisions, separately from vector reconstruction."""
from p4748_panel import *
def report(k):
    d=R/k;rows=read(prev/(k+'.json'))['rows'][:N]
    y=np.load(d/'chain.npz')['logits'][:,:,:11].astype(float)
    q=np.load(R/(k+'_rows.npz'));hit=q['hit'];target=q['lab'];actual=q['choice']
    def top2(v):return v.argsort(-1)[:,:,::-1][:,:,:2]
    s=top2(y)
    sortedY=np.sort(y,axis=2);gap=sortedY[0,:,-1]-sortedY[0,:,-2]
    def cost(m):
        if not m.any():return None
        return dict(n=int(m.sum()),winnerMatch=(actual[:,m]==actual[0,m]).sum(1).tolist(),
            candidate=hit[:,m].sum(1).tolist(),first=q['top'][:,m].sum(1).tolist(),
            newWinner=((actual[:,m]!=s[0,m,0])&(actual[:,m]!=s[0,m,1])).sum(1).tolist(),
            changes=(actual[:,m]!=actual[9,m]).sum(1).tolist())
    both=(hit[0]&hit[0,np.arange(N)^1])
    chosen=hit[0]&~hit[9]
    delta=actual==actual[0];u=~delta[9]
    tests=dict(all=np.ones(N,bool),original=hit[0],allSwitch=u,lost=chosen,low=gap<.5,lowRisk=chosen&(gap<.5),
               both=both,stable=hit[0]&hit[9],aliasRisk=both&~hit[9],lostBothNames=chosen&chosen[np.arange(N)^1])
    # Direction of the actual per-pair effect on all 11 candidates after removing scale.
    z=center(y)
    pairs=np.load(R/f'{k}_pairs.npz');a,b=pairs['a'],pairs['b']
    def norm(v):return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1e-8)
    true=norm(z[0,a]-z[0,b]);alt=norm(z[0,a+1]-z[0,b+1])
    def score(m):
        ans=norm(z[:,a]-z[:,b]);second=norm(z[:,a+1]-z[:,b+1])
        return dict(n=int(m.sum()),altcos=float((true[m]*alt[m]).sum(1).mean()),
            same=(((ans*true+second*alt)*.5).sum(-1)[:,m].mean(1)).tolist(),
            cross=(((ans*alt+second*true)*.5).sum(-1)[:,m].mean(1)).tolist())
    result=dict(sets={name:cost(v)for name,v in tests.items()},pair={q:score(pairs[q])for q in ('all','clean','exact','family','matchedFamily')})
    write(R/(k+'_behavior.json'),result)
    print(k,'candidate agreement other name',[(g,round(v['altcos'],4),np.round(np.array(v['cross'])[[9,10,12,13,15,16]],3))for g,v in result['pair'].items()])
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:report(k)

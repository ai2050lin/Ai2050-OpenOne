"""All primary inferences use the held-out 32 scene pairs."""
from p4756_panel import *
H=slice(TRAIN//2,None)
def ci(v):
    x=np.array(v,dtype=float).reshape(32,-1).mean(1)
    assert np.isfinite(x).all()
    b=np.random.default_rng(4756).choice(x,(2000,len(x))).mean(-1)
    return [float(x.mean()),*np.quantile(b,[.025,.975]).tolist()]
def summarize(x):
    r,b=x
    m=np.stack([r+b,r-b],-1)
    return dict(r=ci(r),b=ci(b),absB=ci(abs(b)),margin=ci(r-abs(b)),positive=int((r>0).sum()),double=int((r>abs(b)).sum()),single=int((m>0).sum()),bothFrames=int((r>abs(b)).reshape(-1,2).all(1).sum()))
def rb(lp):
    # suffix candidate 0 then candidate 1. r and b indexed by two contexts.
    a=lp.reshape(-1,2,N,3).astype(float).mean(-1)
    diff=a[:,0,TRAIN:]-a[:,1,TRAIN:]
    return np.stack([(diff[:,::2]-diff[:,1::2])/2,(diff[:,::2]+diff[:,1::2])/2],1)
def aligned(x,y):
    return float(np.corrcoef(x.ravel(),y.ravel())[0,1])if min(x.std(),y.std())>1.e-9 else None
def metric(k,j):
    p=np.load(R/k/f'pred{j}.npz');w=np.load(R/k/f'write{j}.npz')
    gram=w['gram'][TRAIN:].astype(float)
    result=dict(indices=p['chosen'].tolist(),ctrl=p['ctrl'].tolist(),matching=float(w['controlError']))
    for idx,name in enumerate(['early','receiver','wrong','random'],2):
        cost=gram[:,idx,idx];goal=gram[:,0,0];a=gram[:,idx,0]
        cos=a/np.maximum(np.sqrt(cost*goal),1e-12)
        ratio=np.sqrt(cost/np.maximum(goal,1e-12))
        result[name]=dict(cos=ci(cos),ratio=ci(ratio),normCorr=aligned(cost**.5,goal**.5),sse=ci(2*a-cost),
            score=float((2*a-cost).sum()/goal.sum()),improved=int((2*a>cost).sum()),pos=int((a>0).sum()))
    return result
def evaluate(k,fp):
    d=R/k;doc=read(R/(k+'.json'));rows=read(R/'rows.json')
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    points=read(d/'audit.json')['points']
    v={j:dict(np.load(d/f'lens{j}.npz')) for j in points}
    nat=v[points[-1]]
    z=rb(nat['lp'])
    geo={}
    for j,h in v.items():
        x=rb(h['lp']);a,b=x[0];base=summarize(x[0])
        base.update(rCorr=aligned(a,z[0,0]),bCorr=aligned(b,z[0,1]),vsWrong=ci(a-x[1,0]),vsIt=ci(a-x[2,0]))
        geo[j]=base
    eff=np.load(d/'effects.npz');raw=np.load(d/'output.npz');foil=np.load(d/'foil.npz')
    acts=rb(eff['lp']);ctrl=rb(foil['lp'])
    free=read(d/'free.json');hit=0
    for i,r in enumerate(rows):
        item=dict(**r,model=k,split='discovery'if i%N<TRAIN else'hold',suffix=doc['rows'][i]['suffix'],
            greedyWithGold=nat['first'][0,i].tolist(),lp=nat['lp'][0,i].tolist(),lens=[float(v[j]['lp'][0,i].mean())for j in points])
        if i<2*N:
            item.update(arms=eff['lp'][:,i].tolist(),kl=raw['kl'][:,i%N].tolist(),top=raw['tokens'][:,i%N,0].tolist())
        else:item.update(removed=foil['lp'][0,i-2*N].tolist())
        if TRAIN<=i<N:
            item.update(freeIds=free[i-TRAIN],freeText=tok.decode(free[i-TRAIN],skip_special_tokens=False))
            hit+=int(free[i-TRAIN]==doc['rows'][i+(i%2)*N]['suffix'])
        fp.write(json.dumps(item,ensure_ascii=False)+'\n')
    r,b=acts.transpose(1,0,2);ok=r>abs(b)
    good=(z[:,0]>abs(z[:,1]))
    summary={}
    for j,name in enumerate(A):
        pre=summarize(acts[j])
        pre.update(kl=ci(raw['kl'][j,TRAIN:]),drop=ci(r[0]-r[j]),gain=ci(r[j]-r[3]),
           rError=ci(abs(r[j]-r[0])),bError=ci(abs(b[j]-b[0])),
           harm=int((ok[0]&~ok[j]).sum()),new=int((~ok[0]&ok[j]).sum()),
           recovered=int((ok[0]&~ok[3]&ok[j]).sum()),hurt=int((ok[0]&ok[3]&~ok[j]).sum()))
        summary[name]=pre
    harm=r[0]-r[3]
    loss=z[1:,0]-ctrl[:,0]
    tests=dict(realVsWrong=z[0,0]-z[1,0],realVsIt=z[0,0]-z[2,0],damage=harm,vsControl=r[4]-r[3],
        moreWrong=harm-loss[0],moreIt=harm-loss[1],interaction=r[1]+r[2]-r[0]-r[3],
        att=r[3]-r[5],mlp=r[3]-r[6],joint=r[3]-r[7],coop=r[3]-r[5]-r[6]+r[7],
        rescue=r[9]-r[3],shuffle=r[9]-r[11],random=r[9]-r[12],vsEarly=r[9]-r[8],reverse=r[9]-r[10],
        closer=abs(r[3]-r[0])-abs(r[9]-r[0]),bias=abs(b[3]-b[0])-abs(b[9]-b[0]))
    intervals={q:ci(u)for q,u in tests.items()}
    batches={'role':['realVsWrong','realVsIt'],'lesion':['damage','vsControl'],'specific':['moreWrong','moreIt'],'replacement':['rescue','shuffle','random']}
    checks={key:all(intervals[u][1]>0 for u in items)for key,items in batches.items()}
    checks.update(accepted=all(checks.values()))
    np.savez(R/(k+'_matrix.npz'),axes=acts,original=z,foil=ctrl,**tests)
    result=dict(lens=geo,controls=[summarize(a)for a in z],foil=[summarize(a)for a in ctrl],arms=summary,ci=intervals,
        gate=checks,freeHit=hit,eligible=int((good[0]&~good[1]&~good[2]).sum()),
        cleanOnly=int((good[0]&~good[1]).sum()),activated={j:metric(k,j)for j in doc['layers']})
    write(R/(k+'_summary.json'),result)
    print(k,checks,'true/wrong/it',[(v['positive'],v['double'])for v in result['controls']], 'lesion',intervals['damage'],'vsActive',intervals['vsControl'],'gain',intervals['rescue'],flush=True)
    return result
if __name__=='__main__':
    with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for k in MODELS:evaluate(k,fp)

"""All primary inferences use the held-out 32 target words."""
from p4757_predict import *
H=slice(TRAIN//2,None)
def conditional(a,keep,n):
    num=(a*keep).reshape(n,-1).sum(1);den=keep.reshape(n,-1).sum(1)
    if not den.sum():return None
    boot=np.random.default_rng(4757).integers(n,size=(2000,n))
    valid=den[boot].sum(1)>0
    return [float(num.sum()/den.sum()),*np.quantile(num[boot[valid]].sum(1)/den[boot[valid]].sum(1),[.025,.975]).tolist()]
def two(a):
    diff=np.diff(a.sum(1).reshape(2,N)[:,TRAIN:],axis=0)[0]
    return (diff[::2]<0)&(diff[1::2]>0)
def ci(v,n=32):
    x=np.array(v,dtype=float).reshape(n,-1).mean(1)
    assert np.isfinite(x).all()
    b=np.random.default_rng(4757).choice(x,(2000,len(x))).mean(-1)
    return [float(x.mean()),*np.quantile(b,[.025,.975]).tolist()]
def summarize(x,n=32):
    r,b=x
    m=np.stack([r+b,r-b],-1)
    return dict(r=ci(r,n),b=ci(b,n),absB=ci(abs(b),n),margin=ci(r-abs(b),n),positive=int((r>0).sum()),double=int((r>abs(b)).sum()),single=int((m>0).sum()),bothFrames=int((r>abs(b)).reshape(-1,2).all(1).sum()))
def rb(lp):
    # suffix candidate 0 then candidate 1. r and b indexed by two contexts.
    a=lp.reshape(-1,2,N,3).astype(float)[:,:,:,1]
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
        base.update(rCorr=aligned(a,z[0,0]),bCorr=aligned(b,z[0,1]),vsWrong=ci(a-x[1,0],16),vsIt=ci(a-x[2,0]))
        geo[j]=base
    eff=np.load(d/'effects.npz');raw=np.load(d/'output.npz');foil=np.load(d/'foil.npz')
    acts=rb(eff['lp']);ctrl=rb(foil['lp'])
    free=read(d/'free.json');hit=0
    for i,r in enumerate(rows):
        item=dict(**r,model=k,split='discovery'if i%N<TRAIN else'hold',suffix=doc['rows'][i]['suffix'],
            greedyWithGold=nat['first'][0,i].tolist(),lp=nat['lp'][0,i].tolist(),lens=[float(v[j]['lp'][0,i,1])for j in points])
        if i<2*N:
            item.update(arms=eff['lp'][:,i].tolist(),kl=raw['kl'][:,i%N].tolist(),top=raw['tokens'][:,i%N,0].tolist(),top2=raw['tokens'][:,i%N].tolist(),logits2=raw['values'][:,i%N].tolist())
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
    m=r-abs(b)
    pick=np.load(d/'forecast.npz')
    chosen=pick['pick'][H];ix=np.arange(len(chosen))
    sm=m[chosen,ix]
    pred=pick['pred'][:,H]
    actual=acts.transpose(0,2,1)
    truth=np.concatenate([actual[:1],actual[3:4]-actual[:1],actual[doses]-actual[3:4]])
    evaluation={}
    for j,kind in enumerate(['natural','lesion','null','half','receiver','double','reverse']):
        if kind=='null':continue
        dy=truth[j];est=pred[j];base=pick['mean'][j]
        evaluation[kind]={}
        for col,title in enumerate(['r','b']):
            yy=dy[:,col];pp=est[:,col];bb=base[col]
            evaluation[kind][title]=dict(mae=ci(abs(pp-yy)),corr=aligned(yy,pp),meanBase=ci(abs(bb-yy)),advantage=ci(abs(bb-yy)-abs(pp-yy)))
    tests=dict(realVsWrong=z[0,0]-z[1,0],realVsIt=z[0,0]-z[2,0],damage=harm,vsControl=r[4]-r[3],
        moreWrong=harm-loss[0],moreIt=harm-loss[1],interaction=r[1]+r[2]-r[0]-r[3],
        weak=m[0]-m[3],vsFresh=r[7]-r[3],newVsActive=r[4]-r[7],positions=r[3]+r[5]-r[0]-r[6],
        rescue=r[9]-r[3],gain=sm-m[3],shuffle=sm-m[11],random=sm-m[12],reverse=sm-m[10],vsFixed=sm-m[9],
        absoluteBias=abs(b[chosen,ix])-abs(b[3]),selectedR=r[chosen,ix]-r[3],selectedB=b[chosen,ix]-b[3])
    intervals={q:ci(u,16 if q in ('realVsWrong','moreWrong')else 32) for q,u in tests.items()}
    eligible=ok[0]
    for name in ['damage','weak','gain','moreWrong','vsControl']:
        intervals[name+'Eligible']=conditional(tests[name],eligible,16 if name=='moreWrong' else 32)
    damaged=ok[0]&~ok[3]
    injured=int(damaged.reshape(-1,2).any(1).sum())
    hurt=int((ok[0]&ok[3]&(sm<=0)).sum())
    count=dict(eligible=int(eligible.sum()),lostWords=injured,recovered=int((damaged&(sm>0)).sum()),hurt=hurt,selectedDouble=int((sm>0).sum()),counts={A[j]:int((chosen==j).sum())for j in doses})
    batches={'role':['realVsWrong','realVsIt'],'lesion':['damage','vsControl','weak'],'specific':['moreWrong','moreIt'],'replacement':['gain','shuffle','random']}
    checks={key:all(intervals[u][1]>0 for u in items)for key,items in batches.items()}
    checks.update(lossWords=injured>=3,safety=hurt==0,forecast=all(evaluation[v][w]['advantage'][1]>0 for v in ('natural','receiver')for w in ('r','b')))
    checks.update(accepted=all(checks.values()))
    stop=np.load(d/'stop.npz')
    rawstop=stop['logits'].astype(float)
    dm=rawstop[0]-rawstop[3]
    effects=eff['lp'].astype(float)
    period=effects[0,:,2]-effects[3,:,2]
    def held(a):return a.reshape(2,N)[:,TRAIN:].T
    def punctuation(a):return dict(mean=ci(held(a)),abs=ci(abs(held(a))),effect=ci(rb(np.repeat(a[None,:,None],3,2))[0,0]))
    end=dict(cols=stop['cols'].tolist(),dot=punctuation(period),comma=punctuation(dm[:,1]-dm[:,0]),
        eos=[punctuation(dm[:,1]-v)for v in dm[:,2:].T],first=ci(held(effects[0,:,0]-effects[5,:,0])),
        contentVsPunctuation=int(np.sum((m[0]>0)!=two(effects[0]))),
        allLost=int(np.sum(two(effects[0])&~two(effects[3]))))
    np.savez(R/(k+'_matrix.npz'),axes=acts,original=z,foil=ctrl,selected=chosen,**tests)
    result=dict(lens=geo,controls=[summarize(a,16 if i==1 else 32)for i,a in enumerate(z)],foil=[summarize(a,16 if i==0 else 32)for i,a in enumerate(ctrl)],arms=summary,ci=intervals,
        gate=checks,freeHit=hit,selected=count,forecast=evaluation,end=end,eligible=int((good[0]&~good[1]&~good[2]).sum()),
        cleanOnly=int((good[0]&~good[1]).sum()),activated={j:metric(k,j)for j in doc['layers']})
    write(R/(k+'_summary.json'),result)
    print(k,checks,'true/wrong/it',[(v['positive'],v['double'])for v in result['controls']], 'lesion',intervals['damage'],'vsActive',intervals['vsControl'],'gain',intervals['gain'],flush=True)
    return result
if __name__=='__main__':
    with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for k in MODELS:evaluate(k,fp)

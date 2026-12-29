"""Natural and causal comparisons. Paired units are 32 topic families or 32 attribute classes."""
from p4755_panel import *
def ci(x):
    a=np.asarray(x,dtype=float).reshape(32,-1).mean(1)
    assert np.isfinite(a).all()
    return [float(a.mean()),*np.quantile(np.random.default_rng(4755).choice(a,(2000,32)).mean(1),[.025,.975]).tolist()]
def aggregate(lp,mask,avg=True):
    return (lp*mask).sum(-1)/(mask.sum(-1).clip(min=1) if avg else 1)
def choices(v):
    m=2*np.arange(E)%4
    mat=np.stack([v[:E],v[N:N+E]],-1)
    delta=(mat[:,0]-mat[:,1])*(1-m)
    dec=delta.reshape(32,2,2,2,2,2)
    typ=v[N+E:N+E+512].reshape(-1,2)
    other=v[-512:].reshape(-1,2)
    y=np.arange(len(BASE));q=y%2
    ph=(typ[y,q]-typ[y,1-q])
    a=mat[BASE]
    four=(a[y,q]>np.maximum(a[y,1-q],other.max(1)))
    idd=a[y,q]-other[y,q]
    dob=(delta[BASE]>0).reshape(-1,2).all(1);it=(ph>0).reshape(-1,2).all(1)
    # Check both possible targets for the same cue pair and layout.
    fourgroup=four.reshape(32,2,2,2).all((1,3))
    size=np.indices(dec.shape)
    later=size[4]!=size[5]
    return dict(wins=int((dec>0).sum()),paired=int((dec>0).all(-1).sum()),allLayout=int((dec>0).all((2,3,4,5)).sum()),
        nBase=int(dob.sum()),it=int(it.sum()),extra=int((dob&~it).sum()),reverse=int((it&~dob).sum()),four=int(four.sum()),
        bothID=int((idd>0).reshape(32,2,2,2).all(1).sum()),allFour=int(fourgroup.sum()),qualified=(dob&~it).tolist(),groups=fourgroup.tolist(),
        gaps=dict(role=ci(dec),identity=ci(idd),vsIt=ci(delta[BASE]-ph),position=ci(dec[later]-dec[~later]),
                  tail=ci(dec[:,:,:,1]-dec[:,:,:,0]),inner=ci(dec[:,:,1]-dec[:,:,0]),
                  cross=ci(dec[:,:,1,1]-dec[:,:,1,0]-dec[:,:,0,1]+dec[:,:,0,0])),
        within=dec.mean((0,1,4,5)).tolist())
def full_scores(v):
    # Gloss 0 for every base prompt, then gloss 1. Conditions on observed prompt only.
    g=(v[:,:len(BASE)]-v[:,len(BASE):])*(1-2*(BASE%2))[None]
    d={j:y for j,y in zip(FULL,g)}
    # positive = damage from removal, interaction = joint loss minus sum
    contrasts=dict(lossA=d[0]-d[1],lossB=d[0]-d[2],lossAB=d[0]-d[3],
        interaction=d[1]+d[2]-d[0]-d[3],mlpComp=d[3]-d[6],true16=d[12]-d[3],
        pred16=d[14]-d[3],pred256=d[15]-d[3],overShuffle=d[15]-d[16],oracle=d[18]-d[3])
    gap={k:ci(a)for k,a in contrasts.items()}
    return dict(gap=gap,avg=g.mean(1).tolist(),wins=(g>0).sum(1).tolist(),
                passed=bool(min(gap['pred256'][1],gap['overShuffle'][1])>0))
def evaluate(k,sink):
    d=R/k;doc=read(R/(k+'.json'));rows=read(R/'rows.json');tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    f=dict(np.load(d/'output.npz'));na=dict(np.load(d/'gloss.npz'));ca=dict(np.load(d/'continued.npz'))
    scores=aggregate(na['lp'][0].astype(float),na['mask']);total=aggregate(na['lp'][0].astype(float),na['mask'],False)
    full=aggregate(ca['lp'].astype(float),ca['mask'])
    fullsum=aggregate(ca['lp'].astype(float),ca['mask'],False)
    K=f['kl'].T.astype(float);assert np.isfinite(K).all() and K.min()>-.0001
    result=dict(natural=choices(scores),sumNatural=choices(total),full=full_scores(full),sumFull=full_scores(fullsum))
    available={row:j for j,row in enumerate(np.r_[BASE,BASE+N])}
    for i,r in enumerate(rows):
        info=dict(model=k,id=i,text=r['text'],kind=r['kind'],answer=r['answer'])
        if i<N:info.update(tokens=f['tokens'][:,i,0].tolist(),KL=K[i].tolist(),first=tok.decode([int(f['tokens'][0,i,0])],skip_special_tokens=False))
        if r['answer']:
            n=len(doc['rows'][i]['suffix'])
            info.update(gold=r['gold'],candidate=r['cand'],lp=na['lp'][0,i,:n].tolist(),mean=float(scores[i]),sum=float(total[i]),
              teacherTop=na['first'][0,i,:n].tolist(),teacherDecoded=tok.decode(na['first'][0,i,:n].tolist(),skip_special_tokens=False))
            if i in available:info.update(continued=full[:,available[i]].tolist())
        sink.write(json.dumps(info,ensure_ascii=False)+'\n')
    gold=np.arange(E)+N*(np.arange(E)%2)
    matches=(na['target'][gold]==na['first'][0,gold])|~na['mask'][gold]
    result['strict']=int(matches.all(1).sum());result['first']=int(matches[:,0].sum())
    x=dict(np.load(d/'prediction.npz'));pred=x['pred'].astype(float)
    z=np.load(d/'routed.npy',mmap_mode='r')
    gr=doc['groups'];bid=gr['big']
    sel=np.array([[bid.index(v) for v in gr['S'][r['task']]+gr['U'][r['task']]] for r in rows[:N]])
    own=z[0][:,bid].astype(float);bad=z[3][:,bid].astype(float)
    errs=((pred[:3]-own)**2)[:,np.arange(N)[:,None],sel].sum(-1)
    errCh=((pred[3]-own+bad)**2)[np.arange(N)[:,None],sel].sum(-1)
    baseCh=((own-bad)**2)[np.arange(N)[:,None],sel].sum(-1)
    mat={}
    for key,idx in [('sense',np.arange(E)),('attr',np.arange(E,N))]+[(name,np.arange(E+i,N,4)) for i,name in enumerate(tasks[:4])]:
        y=K[idx].T
        gain={u:ci(y[a]-y[b])for u,a,b in [('vsAB',3,15),('vsRandom',17,15),('vsShuffle',16,15),
             ('vsLocal',14,15),('oracleGain',3,18),('true16',3,12),('early',3,10),('receiver',3,11),('delta16',3,13),
             ('gainVsEarly',10,11),('ctrlHeads',3,4),('attComp',5,3),('mlpComp',6,3),('bothComp',7,3)]}
        mat[key]=dict(n=len(idx),kl=y.mean(1).tolist(),gap=gain,better=int((y[15]<y[3]).sum()),
            frac=(1-errs[:,idx].sum(1)/errs[0,idx].sum()).tolist(),
            change=float(1-errCh[idx].sum()/baseCh[idx].sum()),
            passed=bool(min(gain[q][1]for q in ['vsAB','vsRandom','vsShuffle'])>0),
            topChanged=(f['tokens'][:,idx,0]!=f['tokens'][0,idx,0]).sum(1).tolist())
    result['tests']=mat
    write(R/(k+'_score.json'),result)
    print(k,'natural',result['natural']['paired'],result['natural']['allFour'],'KL',[(key,mat[key]['passed'])for key in ['sense','attr']],'gloss rescue',result['full']['gap']['pred256'],flush=True)
if __name__=='__main__':
    with (R/'case_results.jsonl').open('w',encoding='utf8')as sink:
        for k in MODELS:evaluate(k,sink)

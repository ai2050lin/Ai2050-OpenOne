"""Predeclared paired natural and functional contrasts. No test-fitted normalizer."""
from p4754_panel import *
def ci(x):
    x=np.asarray(x,dtype=float)
    assert x.shape==(32,) and np.isfinite(x).all()
    return [float(x.mean()),*np.quantile(np.random.default_rng(4754).choice(x,(2000,len(x))).mean(1),[.025,.975]).tolist()]
def grouped(x):
    return x.reshape(32,-1).mean(1)
def measures(k,sink):
    d=R/k;rows=read(R/'rows.json');doc=read(R/(k+'.json'))
    f=dict(np.load(d/'output.npz'));base=dict(np.load(d/'base.npz'))
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    K=f['kl'].T.astype(float)
    assert K.shape==(N,len(ARMS)) and np.isfinite(K).all() and K.min()>-.0001
    yl=[];yp=[];emb=[];free=[];complete=[]
    for i,r in enumerate(rows):
        data,idx=(f,i)if i<N else(base,i-N)
        top=data['tokens'][:,idx,0];first=[tok.decode([int(v)],skip_special_tokens=False) for v in top]
        row=dict(model=k,row=i,text=r['text'],tokens=top.tolist(),first=first,KL=data['kl'][:,idx].tolist(),arms=ARMS if i<N else ['clean'])
        if r['task']==4:
            opts=r['candidates']
            y=data['logits'][:,idx][:,[doc['words'].index(w)for w in opts]].astype(float)
            row.update(options=opts,scores=y.tolist())
            if i<N:
                q=r['identity']*2+r['role']
                yl.append(y[:,[q,q^1,q^2,q^3]]);free.append(first[0].strip()==opts[q])
                row.update(target=opts[q],margin=(y[:,q]-y[:,q^1]).tolist())
            else:yp.append(y[0])
        sink.write(json.dumps(row,ensure_ascii=False)+'\n')
    # family, identity, distance, order of cue texts, semantic role, arm
    y=np.array(yl).reshape(32,2,2,2,2,len(ARMS),4)
    margins=y[...,0]-y[...,1];identity=y[...,0]-y[...,2]
    clean=margins[...,0];z=np.array(yp).reshape(32,2,2,2,2,2)
    neutral=(z[...,0]-z[...,1]).transpose(0,4,1,2,3)*[1,-1]
    good=(clean>0).all(-1);it=(neutral>0).all(-1)
    valid=good&~it
    four=(y[...,0,None]>y[...,1:]).all(-1)
    rid=np.indices(clean.shape);first=rid[3]==rid[4]
    diff=clean-neutral
    def compare(x):
        def mean(mask):return x[mask].reshape(32,-1).mean(1)
        return dict(overall=ci(grouped(x)),farMinusNear=ci(grouped(x[:,:,1]-x[:,:,0])),
                    lateMinusEarly=ci(mean(~first)-mean(first)),
                    cells=[[float(mean((rid[2]==h)&(first==a)).mean()) for a in (True,False)] for h in (0,1)])
    loss=margins.reshape(32,-1,len(ARMS)).mean(1)
    signs={nm:ci(loss[:,i]-loss[:,j])for nm,i,j in [
        ('term',0,1),('use',0,2),('ignore',0,3),('joint',0,4),('useOverIgnore',3,2),('aboveCtrl',5,4),
        ('predMean',10,7),('predShuffle',10,11),('predDelete',10,6),('routePred',21,4),('routeTrue',20,4)]}
    role=dict(both=int(good.sum()),it=int(it.sum()),exclusive=int(valid.sum()),reverse=int((it&~good).sum()),
              correct=int((clean>0).sum()),bothObjects=int((identity[...,0]>0).all(1).sum()),
              bothAll=int(four[...,0].all(1).all(-1).sum()),four=int(four[...,0].sum()),free=int(sum(free)),
              delta=compare(diff),margin=compare(clean),identity=compare(identity[...,0]),omitted=compare(neutral),
              signed=signs,means=loss.mean(0).tolist(),eligible=margins[valid].mean((0,1)).tolist()if valid.any()else None,
              valid=valid.tolist(),byArmBoth=(margins>0).all(4).sum((0,1,2,3)).tolist())
    np.savez(R/(k+'_semantic.npz'),margin=margins,identity=identity,neutral=neutral,valid=valid,four=four)
    dose=dict(np.load(d/'dose.npz'))
    est=np.load(d/'pred.npy').astype(float)
    err=((est-dose['own'][None])**2).sum(-1).T
    stat={}
    subsets={tasks[i]:np.arange(i,512,4)for i in range(4)}
    subsets.update(all=np.arange(512),bridge=np.arange(512,C),sense=np.arange(C,N))
    for key,sel in subsets.items():
        a=K[sel].reshape(32,-1,len(ARMS)).mean(1)
        e=err[sel].reshape(32,-1,5).mean(1)
        def gap(i,j):return ci(a[:,i]-a[:,j])
        pairs={nm:gap(i,j)for nm,i,j in [
          ('meanMinusPred',7,10),('shuffleMinusPred',11,10),('deleteMinusPred',6,10),
          ('routePred',4,21),('routeTrue',4,20),('routeCtrl',4,5),('useOverIgnore',2,3),
          ('UminusS',19,18),('dirMinusSize',16,17),('sumInteraction',19,16),('transferCost',15,6),
          ('wordCost',13,6),('frameCost',14,6),('UwordVsFrame',22,23)]}
        pairs['dirSizeInteraction']=ci(a[:,19]-a[:,16]-a[:,17]+a[:,0])
        pairs['wordFrameInteraction']=ci(a[:,15]-a[:,13]-a[:,14]+a[:,0])
        pairs['wordFrameU']=ci(a[:,19]-a[:,22]-a[:,23]+a[:,0])
        stat[key]=dict(n=len(sel),kl=a.mean(0).tolist(),relative=(1-e.mean(0)/e[:,0].mean()).tolist(),
            sse=e.mean(0).tolist(),mseAdv=[ci(e[:,0]-e[:,j])for j in range(1,5)],diff=pairs,
            worse=int((K[sel,15]>K[sel,6]).sum()),topChanged=(f['tokens'][:,sel,0]!=f['tokens'][0,sel,0]).sum(1).tolist(),
            medianCos=float(np.median(dose['cos'][sel])),medianRatio=float(np.median(dose['norm'][1,sel]/dose['norm'][0,sel])),
            passPred=bool(min(ci(e[:,0]-e[:,3])[1],pairs['meanMinusPred'][1],pairs['shuffleMinusPred'][1],pairs['deleteMinusPred'][1])>0))
    results=dict(role=role,tests=stat)
    write(R/(k+'_score.json'),results)
    print(k,[role[p]for p in ['correct','both','it','exclusive','four','bothAll','free']],role['delta']['overall'],
          stat['all']['relative'],stat['all']['passPred'],flush=True)
if __name__=='__main__':
    with (R/'case_results.jsonl').open('w',encoding='utf8')as sink:
        for k in MODELS:measures(k,sink)

"""P4709. Cluster contrasts, out-of-sample border scores and discrete events."""
import json
from p4709_predict import *
def load(tag):
    folder=R/tag[0]
    rows=read(R/f'{tag}.json')['rows']
    A=dict(np.load(folder/'anchors.npz'))
    cal=np.load(folder/'cal.npy').reshape(48,3,11)
    pref=np.array([cal[r['g'],r['order'][r['slot']]].argmax()for r in rows])
    return rows,A,pref,np.load(folder/'held.npy'),dict(np.load(folder/'initial.npz')),dict(np.load(folder/'surface.npz'))
def margins(x,pref):
    i=np.arange(len(pref))
    return x[...,i,pref]-x[...,i,pref[i^1]]
def ratio(a,b):return float(a/b)if b else None
def ci(x,y=None):
    x=np.asarray(x).astype(float);n=len(x)
    idx=np.random.default_rng(4709).integers(n,size=(4000,n))
    if y is None:y=np.ones(n)
    s=x[idx].sum(1)/y[idx].sum(1)
    return [float(x.sum()/y.sum()),*np.quantile(s,[.025,.975]).tolist()]
def effects(rows,A,pref):
    keep=pref!=pref[np.arange(len(pref))^1]
    ok=keep[::8]
    assert (keep==ok.repeat(8)).all()
    def cells(x):
        x=x.reshape(48,2,2,2).mean(3)[ok]
        # Each group contributes all matched cells, both directions.
        cnt=x[:,1]-x[:,0]
        lex=x[:,:,1]-x[:,:,0]
        fill=np.array([r['text'].startswith('This') for r in rows[::8]])[ok]
        return dict(all=ci(x.mean((1,2))),cell=[ci(q) for q in x.reshape(len(x),4).T],
            count=ci(cnt.mean(1)),lex=ci(lex.mean(1)),both=ci(cnt[:,1]-cnt[:,0]),
            fill=[ci(cnt[fill==i].mean(1)) for i in [1,0]])
    scores=A['y'].astype(float)
    m=margins(scores,pref)
    h0=margins(A['hNoise'],pref);v0=margins(A['vNoise'],pref)
    winner=scores.argmax(-1)
    eff=dict(h=m[0]-m[6],v=m[0]-m[2],full=m[0]-m[8],interaction=m[6]+m[2]-m[0]-m[8],
             advantage=m[6]-m[2],overH=h0-m[6],overV=v0-m[2],
             hNoise=m[0]-h0,vNoise=m[0]-v0,
             initial=m[0],directH=m[6],directV=m[2],both=m[8],
             half=m[4],Hhalf=m[3],Vhalf=m[1],
             calHit=winner[0]==pref,oppositeHit=winner[8]==pref[np.arange(len(pref))^1],
             flip=winner[8]!=winner[0],noiseHflip=A['hNoise'].argmax(-1)!=winner[0],
             noiseVflip=A['vNoise'].argmax(-1)!=winner[0])
    report={k:cells(v)for k,v in eff.items()}
    # Interaction might cancel under bidirectional averaging: compute L2 using all 55 gaps.
    y=center(scores);i=y[6]+y[2]-y[0]-y[8]
    diff=y[0]-y[8]
    def rms(x):return np.sqrt(.2*np.square(x).sum(-1))
    report['extraRms']=cells(rms(i))
    report['switchRms']=cells(rms(diff))
    report['absInteraction']=cells(abs(eff['interaction']))
    report['eligibleGroups']=int(ok.sum())
    for name,s in [('allRows',np.ones_like(keep)),('equal',~keep),('distinct',keep)]:
        report[name]=dict(rows=int(s.sum()),flip=int((eff['flip']&s).sum()),
            calHit=int((eff['calHit']&s).sum()),oppositeHit=int((eff['oppositeHit']&s).sum()),
            interactionRMS=float(rms(i[s]).mean()),switchRMS=float(rms(diff[s]).mean()))
    return report
def initial_scores(y,pred):
    y=center(y)
    rank=np.argsort(-y,axis=-1)
    n=len(y);i=np.arange(n)
    z=pred['mean']
    ss=lambda x:np.sum((center(x)-y)**2,-1)
    err={k:ss(x)for k,x in pred.items()}
    lead=lambda a:np.diff(np.sort(a)[:,-2:],axis=-1)[:,0]
    low=lead(y)<=1
    out={}
    for key,x in pred.items():
        p=np.argsort(-x,axis=-1)
        good=p[:,0]==rank[:,0]
        out[key]=dict(n=n,R=1-ratio(err[key].sum(),err['mean'].sum()),gapRMSE=float(np.sqrt(.2*err[key].mean())),
            hit=int(good.sum()),pair=int((np.sort(p[:,:2])==np.sort(rank[:,:2])).all(1).sum()),
            leadMAE=float(abs(lead(y)-lead(x)).mean()),
            actualPairMAE=float(abs(lead(y)-x[i,rank[:,0]]+x[i,rank[:,1]]).mean()),
            low=int(low.sum()),lowHit=int((low&good).sum()))
    if n==384:
        group=lambda a:a.reshape(48,8).sum(1)
        out['gain']={k:ci(group(err[k]-err['full14']),group(err['mean']))for k in ['mean','full0','plain14','full8','last14']}
    return out
def event(obs,guess,correct):
    n=int(obs.sum());tp=int((obs&guess).sum());m=int(guess.sum())
    g=int(obs.reshape(len(obs),48,8).any(axis=(0,2)).sum())
    return dict(n=n,groups=g,tp=tp,fp=m-tp,fn=n-tp,exact=int((obs&guess&correct).sum()),
        precision=ratio(tp,m),recall=ratio(tp,n),F1=ratio(2*tp,m+n),usable=n>=20 and g>=10 and 2*tp>=max(n,m))
def forecast(y,pred,y0):
    y=center(y);z=center(y0)
    r=np.argsort(-z);w=y.argmax(-1)
    low=np.diff(np.sort(z)[:,-2:],axis=-1)[:,0]<=1
    no12=lambda u:(u!=r[None,:,0])&(u!=r[None,:,1])
    diff=lambda u:u!=r[None,:,0]
    group=lambda x:x.reshape(len(y),48,8).sum((0,2))
    err={k:group(np.sum((center(v)-y)**2,-1))for k,v in pred.items()}
    base=err['constant']
    out={}
    for k,x in pred.items():
        p=x.argmax(-1);hit=p==w
        out[k]=dict(n=int(hit.size),hit=int(hit.sum()),acc=float(hit.mean()),
          R=1-ratio(err[k].sum(),base.sum()),gapRMSE=float(np.sqrt(.2*err[k].sum()/hit.size)),
          flip=event(diff(w),diff(p),hit),third=event(no12(w),no12(p),hit),
          low=int(len(w)*low.sum()),lowHit=int(hit[:,low].sum()),lowFlip=event(diff(w)&low,diff(p)&low,hit))
    out['gain']={k:ci(x-err['local'],base)for k,x in err.items()if k!='local'}
    return out
def score(tag):
    rows,A,pref,y,init,sur=load(tag)
    actual=A['natural'][576:];old=np.array([r['fam']<3 for r in rows])
    folds=dict(primary=slice(0,384),oldverb=slice(384,768),oldname=slice(768,None),
       seenLex=np.where(old)[0],newLex=np.where(~old)[0])
    first={k:initial_scores(actual[u],{m:v[u]for m,v in init.items()})for k,u in folds.items()}
    inter=np.array([min(p)>=0 for p in hold])
    fr={k:forecast(y[u],{m:v[u]for m,v in sur.items()},A['y'][0])for k,u in [('interp',inter),('extra',~inter)]}
    q=effects(rows,A,pref)
    # Full row-wise ledger incl. all held doses and the signed 55-gap error norm.
    yy=np.concatenate([A['y'],y]);yh=np.concatenate([A['y'],sur['local']])
    m=margins(yy,pref)
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as f:
        for i,r in enumerate(rows):
            entry=dict(row=i,other=i^1,text=r['text'],own=colors[pref[i]],otherColor=colors[pref[i^1]],
               initial=colors[init['full14'][i].argmax()],grid=[
               [a,b,j<9,colors[yy[j,i].argmax()],colors[yh[j,i].argmax()]if j>=9 else None,
                float(m[j,i]),float(np.sqrt(.2*np.sum(center(yy[j,i]-yh[j,i])**2))) if j>=9 else None]
               for j,(a,b) in enumerate(anchor+hold)])
            f.write(json.dumps(entry,ensure_ascii=False)+'\n')
    write(R/f'{tag}_metrics.json',dict(effects=q,initial=first,dose=fr))
    print(tag,'groups',q['eligibleGroups'],'initial',first['primary']['full14'])
    for k in ['advantage','full','interaction','overH','overV']:print(k,*[np.round(q[k][x],3)for x in ('all','count','lex','both')])
    for k,d in fr.items():print(k,d['local'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)

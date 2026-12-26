"""Blind labels accessed only after receipt and score replay checks."""
from p4653_predict import *
from p4651_audit import f
def avg(v,mask=None):
    v=np.asarray(v,dtype=float);v=v if mask is None else v[mask]
    return float(v.mean())if len(v)else None
def ready(p):
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    assert read(p/'lock.json')['pred']==sha(B/'prediction.json')
    assert read(p/'source.json')['p4653_learn.py']==sha(Path(__file__).with_name('p4653_learn.py'))
    for k,h in read(B/'prediction.json').items():assert sha(B/k)==h
    assert np.load(p/'effects.npz')['lock']==sha(p/'cal.npz')
def turn(y,gold):
    # first observed grid point off the natural winner, even if nonmonotone
    winners=y.argmax(-1);events=winners!=gold[:,None]
    first=np.where(events.any(1),events.argmax(1),winners.shape[1])
    label=np.where(events.any(1),winners[np.arange(len(y)),events.argmax(1)],-1)
    return winners,first,label
def audit(tag):
    check_write(B,30<<20)
    p=B/(tag[0]+'3')
    ready(p)
    qual=read(B/'qualification.json');items=qual['items'];dirs=qual['dirs']
    gg=np.array([o['block']for o in dirs]);n=len(dirs)
    gold=np.array([o['gold']for o in dirs])
    t=labels(p,18);m=np.load(B/(tag+'_pred.npz'))
    assert np.array_equal(m['test'],np.load(p/'learn.npz')['ii'])
    methods=['mean','form','h0','h4','h8']
    out={};raw=[];vals={}
    for h in methods:
        stats={};a={}
        for name,y in t.items():
            x=m[h+'_'+name]
            if name=='trajectory':continue
            if x.shape[1]==1:
                val=abs((x-y)[:,0])
            else:val=np.sum(normalized(x)*normalized(y),axis=1)
            a[name]=val;stats[name]=bootstrap(val,gg)
        for k,role in enumerate(['en','zh']):
            y=t['trajectory'][:,:,k];x=m[h+'_trajectory'][:,:,k]
            wh,fh,lh=turn(x,gold);w,f0,l=turn(y,gold)
            assert np.all(np.isfinite(x))
            active=f0<len(y[0])
            metrics=dict(gridHit=(wh==w).mean(1),rmse=np.mean((x-y)**2,axis=(1,2))**.5,
              firstHit=fh==f0,firstWho=(lh==l)&(fh==f0),lastHit=wh[:,-1]==w[:,-1],
              lastStay=gold==w[:,-1],firstStay=~active,predictCross=fh<len(y[0]))
            stats[role]=dict(active=int(active.sum()),onCrossHit=avg(fh==f0,active),
                onCrossWho=avg(lh==l,active),blueFirst=int((l==1).sum()),reversal=int((active&(w[:,-1]==gold)).sum()),
                **{k0:avg(v0)for k0,v0 in metrics.items()})
            for k0,v0 in metrics.items():a[role+k0]=np.array(v0,float)
            for j in range(n):
                raw.append(dict(item=items[dirs[j]['a']]['names'][0],model=h,role=role,first=int(f0[j]),predicted=int(fh[j]),entrant=int(l[j]),guess=int(lh[j]),final=int(w[j,-1]),finalGuess=int(wh[j,-1]),
                   **{key:float(v[j])for key,v in a.items() if key[:1]in 'gvqk'}))
        vals[h]=a;out[h]=stats
    out['gain']={}
    for key in ['g0','g1','gdelta','gturn','v0','v1','vdelta','vturn','qdelta','kdelta','enfirstWho','zhfirstWho','enlastHit','zhlastHit','enrmse','zhrmse']:
        sign=-1 if key.endswith(('turn','rmse'))else 1
        out['gain'][key]={f'{h}_{b}':bootstrap((vals[h][key]-vals[b][key])*sign,gg)for h in ['h0','h4','h8']for b in ['mean','form','h0']if h!=b}
    out['true']={k:bootstrap(t[k][:,0],gg)for k in ['vturn','gturn','qturn','kturn','vlog','glog']}
    # Relative drift evaluated after subtracting the training-panel average.
    out['residual']={}
    for key in ['gdelta','vdelta','qdelta','kdelta','g0','v0']:
        Y=t[key]-m['mean_'+key]
        out['residual'][key]={}
        for h in methods[1:]:
            X=m[h+'_'+key]-m['mean_'+key]
            out['residual'][key][h]=bootstrap((normalized(Y)*normalized(X)).sum(1),gg)
    csvfile(tag+'_forecast.csv',raw)
    write(B/(tag+'_accuracy.json'),out)
    print(tag,out['true'])
    for h in methods:print(h,[round(out[h][k][0],4)for k in ['gdelta','gturn','vdelta','vturn']],*[round(out[h][r]['firstWho'],3)for r in ['en','zh']])
if __name__=='__main__':audit(sys.argv[1])

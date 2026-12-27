"""Evaluation under object and template holdout. Resampling unit = object."""
from p4688_predict import *
import csv

def stat(x,den=None):
    x=np.asarray(x,dtype='float64')
    n=len(x)
    if not n:return None
    den=np.ones_like(x) if den is None else np.asarray(den,dtype='float64')
    assert x.shape==den.shape
    rng=np.random.default_rng(4688)
    sample=rng.integers(0,n,(2000,n))
    def ratio(a,b):return a.mean(0)/np.maximum(b.mean(0),1e-20)
    a=ratio(x,den)
    draws=x[sample].mean(axis=1)/np.maximum(den[sample].mean(axis=1),1e-20)
    assert len(draws)==2000
    conf=np.quantile(draws,[.025,.975],axis=0)
    return np.round(np.stack([a,*conf],-1),7).tolist()
def rms(x):return np.sqrt((x*x).mean(-1))
def winner(x):return x.argmax(-1)
def item(a):
    return a.reshape(len(a)//2,2,*a.shape[1:]).mean(1)
def demean(x):
    x=x.reshape(len(x)//2,2,*x.shape[1:])
    return (x-x.mean(0)).reshape(2*len(x),*x.shape[2:])
def topgap(x):
    t=np.sort(x,axis=-1)
    return t[:,-1]-t[:,-2]
def evaluate(tag):
    d=B/tag[0]
    rows=read(B/f'{tag}_test.json')
    y=truth(d)
    z=dict(np.load(d/'arms.npz'))
    pred=dict(np.load(d/'forecast.npz'))
    mask=np.arange(len(rows))
    main=mask%12<6
    src=np.array([r['source']for r in rows])
    dst=np.array([r['goal']for r in rows])
    options=(np.arange(11)[None,:]!=src[:,None])&(np.arange(11)[None,:]!=dst[:,None])
    diff=src!=dst
    out={}
    for label,subset in [('newFrame',main&(mask%12>=4)),('added',main&(mask%12>=4)&(mask>=64*12)),('oldFrames',main&(mask%12<4)&(mask%12<2))]:
        ind=mask[subset]
        target=y[ind]
        truthY=target[:,2]
        # All 55 pairwise margin errors have the same error ratio as the centred score error.
        a,b=np.triu_indices(11,1)
        var=item((demean(target)**2).mean(-1))
        err={key:item((demean(x[ind]-target)**2).mean(-1))for key,x in pred.items()}
        res={}
        for key,x in pred.items():
            xx=x[ind]
            hat=xx[:,2]
            metrics={}
            rel=stat(var-err[key],var)
            inc=stat(err['0']-err[key],var)
            for j,kind in enumerate(KIND):
                t=target[:,j];p=xx[:,j]
                ids=ind[diff[ind]]
                def margin(v):
                    return v[ids,j,dst[ids]]-v[ids,j,src[ids]]
                metrics[kind]=dict(gain=rel[j],vs0=inc[j],raw=float(rms((p-t).reshape(1,-1))[0]),
                    sign=int((np.sign(margin(y))==np.sign(margin(x))).sum()),n=len(ids),
                    cosine=float(np.sum(p*t)/(np.linalg.norm(p)*np.linalg.norm(t)+1e-20)))
            def third(scores):
                return winner(np.where(options[ind],scores,-np.inf))
            rowdiff=diff[ind]
            trueon=target[:,3]
            predon=xx[:,3]
            event=rowdiff&(winner(trueon)==third(trueon))
            # ranking and margins computed after the predictions were sealed
            res[key]=dict(metrics=metrics,top=int(sum(winner(hat)==winner(truthY))),n=len(ind),
                topGapMAE=float(abs(topgap(hat)-topgap(truthY)).mean()),
                pairs=stat(item(((hat[:,a]>hat[:,b])==(truthY[:,a]>truthY[:,b])).mean(1))),
                third=int(sum((third(predon)==third(trueon))&rowdiff)),thirdN=int(sum(rowdiff)),
                on=int(sum(winner(predon)==winner(trueon))),event=int(sum(event)),
                eventHit=int(sum((winner(predon)==winner(trueon))&event)))
        out[label]=res
    g=y[:,1]
    bands=y[:,7:11]
    A=np.flatnonzero(main&(mask%12>=4))
    def mean_ci(x):return stat(item(x[A]))
    def difference(k):return center(z[k]-z['base'])
    out['effect']=dict(gain=mean_ci(rms(g)),slopes=[mean_ci(rms(bands[:,j]))for j in range(4)],
        error=mean_ci(rms(g-bands.sum(1))),change=mean_ci(rms(y[:,4])),
        zero=mean_ci(rms(difference('zero'))),post=mean_ci(rms(difference('post'))),
        ablation=mean_ci(rms(difference('zero'))-rms(difference('post'))),
        newWinner={k:int(sum(winner(z[k][A])!=winner(z['base'][A])))for k in ['zero','post','low','high','on']},
        # comparison to gain * (-1) across the complete dose; this is not an early prediction
        curvature=mean_ci(rms(difference('zero')+g)),n=len(A))
    with (B/f'{tag}_forecast.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['id','text','source','target','natural','ablated','afterO','predY14','predO14','actual3','pred3',
                    *[v+q for v in ['W','G','Y','on','change']for q in ['Actual','0','4','8','14']]])
        for i,r in enumerate(rows):
            choose=lambda v:colors[int(v.argmax())]
            values=[v[i,k,dst[i]]-v[i,k,src[i]] if diff[i]else '' for k in range(5)for v in [y,*[pred[str(j)]for j in LEVELS]]]
            w.writerow([i,r['text'],colors[src[i]],colors[dst[i]],choose(z['base'][i]),choose(z['zero'][i]),choose(z['on'][i]),
                choose(pred['14'][i,2]),choose(pred['14'][i,3]),
                *[choose(np.where(options[i],v[i,3],-np.inf))if diff[i]else '' for v in (y,pred['14'])],*values])
    write(B/f'{tag}_metrics.json',out)
    print(tag,out['effect'])
    print({k:v['gain']for k,v in out['newFrame']['14']['metrics'].items()})
if __name__=='__main__':
    for tag in sys.argv[1:]or models:evaluate(tag)

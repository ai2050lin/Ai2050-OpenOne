"""Paired assessment. Each object receives one vote. Cluster resampling for plants."""
from p4690_predict import *
def ci(values,clusters=None):
    values=np.asarray(values,dtype=float)
    if clusters is None:clusters=np.arange(len(values))
    labels,index=np.unique(clusters,return_inverse=True)
    rng=np.random.default_rng(4690)
    samples=rng.integers(len(labels),size=(4000,len(labels)))
    totals=np.bincount(index,weights=values)[samples].sum(1)
    counts=np.bincount(index)[samples].sum(1)
    lo,hi=np.quantile(totals/counts,[.025,.975])
    return [values.mean(),lo,hi]
def stage(tag):
    d=B/tag[0]
    lock=read(d/'lock.json')
    assert sha(d/'forecast.npz')==lock['digest']
    assert sha(ROOT/'tests/gpt5/p4690_predict.py')==lock['code']
    assert lock['prior']==sha(prior89/'final.json')
    assert (d/'lock.json').stat().st_mtime<(d/'arms.npz').stat().st_mtime
    return dict(np.load(d/'forecast.npz')),dict(np.load(d/'arms.npz'))
def flips(x,y,a,b):
    w=x.argmax(-1);t=y.argmax(-1)
    first=a.argmax(-1);last=b.argmax(-1)
    changed=w!=t
    guessed=first!=last
    third=changed&(t!=x.argsort(-1)[...,-2])
    guess3=guessed&(last!=a.argsort(-1)[...,-2])
    exact=(w==first)&(t==last)
    fields=dict(tp=changed&guessed,fp=~changed&guessed,fn=changed&~guessed,tn=~changed&~guessed,
        strict=exact&changed,initial=w==first,hit=t==last,shift=changed,third=third,
        thirdHit=third&guess3,thirdFP=~third&guess3,thirdExact=third&exact,
        initiallyRightShift=changed&(w==first),initiallyRightFP=~changed&(w==first)&guessed,
        unexpectedWinner=(last!=t)&(last!=y.argsort(-1)[...,-2]))
    return dict(n=w.size,**{key:int(value.sum())for key,value in fields.items()})
def mse(error):
    return np.mean(error**2,axis=tuple(range(1,error.ndim)))

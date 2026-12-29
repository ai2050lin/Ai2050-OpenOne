"""Forecast using previous model-specific interventions only. No P4723 endpoint read."""
from p4723_panel import *
import numpy as np
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def dif(x):return x[:,0]-x[:,1]
def centered(x):return x-x.mean(-1,keepdims=True)
def coeff(tag):
    k=round(describe(tag)['blocks']*.85)
    y=np.load(prev/tag/'test.npz')['scores'+str(k)].astype('float64')
    g=np.zeros((y.shape[1],4,4,2))
    for a,b in itertools.product(range(4),repeat=2):
        lo,hi=ranges[b];i=1+7*a
        d=lambda z:centered(dif((y[z]-y[i])[:,:,b,lo:hi]))
        x,r=d(i+1),d(0)
        g[:,a,b]=np.stack([(x*r).sum(-1),(x*x).sum(-1)],axis=-1)
    return g
def predict(tag):
    folder=R/tag
    g=coeff(tag)
    def ratio(z):return np.clip(z[...,0]/np.maximum(z[...,1],1e-12),0,1)
    out=dict(fixed=ratio(g.sum(0)))
    for k in [0,8,14]:
        with np.load(prev/tag/f'h{k}.npz')as f,np.load(folder/f'h{k}.npz')as t:
            n=unit(dif(f['name'].reshape(len(g),2,-1))).astype(float)
            h=unit(dif(f['last'])).astype(float)
            tn=unit(dif(t['name'])).astype(float)
            th=unit(dif(t['last'])).astype(float)
        # Each test pair, format, source, target. Cosine squared makes orientation irrelevant.
        nm=np.square(tn@n.T)
        W=nm[:,None,None,None,:]
        if k:
            c=np.square(np.einsum('mfad,nad->mfan',th,h,optimize=True))
            W=(W+c[:,:,:,None,:]+c[:,:,None,:,:])/3
        else:W=np.broadcast_to(W,(len(tn),2,4,4,len(n)))
        wt=np.exp(12*(W-W.max(axis=-1,keepdims=True)))
        out['h'+str(k)]=ratio(np.einsum('mfabn,nabp->mfabp',wt,g,optimize=True))
    return out
def save_forecast(tag):
    path=R/tag
    x=predict(tag)
    assert all(np.isfinite(z).all() for z in x.values())
    f=path/'forecast.npz'
    np.savez(f,**x)
    write(path/'forecast.json',dict(time=time.strftime('%F %T'),boundary='hs14 before B14',digest=sha(f),code=sha(ROOT/'tests/gpt5/p4723_predict.py')))
    return x

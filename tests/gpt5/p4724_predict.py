"""Predict complete score profiles without test labels or test endpoints."""
from p4724_panel import *
import numpy as np
arms='native midpoint G -G U -U joint -joint perpendicular -perpendicular random -random other_query other_name wrong_name drop_G drop_U'.split()
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def predict(folder,dev,ds):
    # learned separately per model, output columns include task, ending, arm and all candidates
    n=len(ds);a=dev*2
    y=np.load(folder/'dev.npy').astype(float).transpose(1,2,0,3,4,5).reshape(a,-1)
    mu=y.mean(0);out={}
    def store(name,p):
        out[name]=p.reshape(n-dev,2,len(arms),2,2,17).transpose(2,0,1,3,4,5)
    store('fixed',np.broadcast_to(mu,((n-dev)*2,len(mu))))
    def fit(name,x):
        k=x@x[:a].T
        store(name,mu+k[a:]@np.linalg.solve(k[:a]+np.eye(a)*.75,y-mu))
    meta=np.load(folder/'lex.npy').astype(float)
    x=meta.reshape(n,2,-1)
    x=np.concatenate([x,x[:,::-1]],-1).reshape(n*2,-1)
    fit('lex',unit(x-x[:a].mean(0)))
    for k in [0,8,14]:
        data=np.load(folder/f'h{k}.npz')
        features=[]
        for name in ['name','end']+(['last'] if k else []):
            h=data[name].reshape(n,2,-1,data['name'].shape[-1]).astype(float)
            cx=h-h[:dev].mean((0,1),keepdims=True)
            for v in (cx,h-h[:,::-1]):
                features.append(unit(v).reshape(n*2,-1)/np.sqrt(h.shape[2]))
        x=np.concatenate(features,-1)/np.sqrt(len(features))
        fit('h'+str(k),x)
    assert all(np.isfinite(z).all() for z in out.values())
    return out
def seal_predict(folder,dev,ds):
    out=predict(folder,dev,ds)
    np.savez(folder/'forecast.npz',**out)
    write(folder/'forecast.json',dict(time=time.strftime('%F %T'),inputs=['lex','h0','h8','h14','dev'],digest=sha(folder/'forecast.npz'),dev=sha(folder/'dev.npy'),code=sha(ROOT/'tests/gpt5/p4724_predict.py')))

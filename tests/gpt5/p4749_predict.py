"""Path forecasts. No held-out labels, late activations, per-template test statistics or partners."""
import numpy as np
def center(y):return y-y.mean(-1,keepdims=True)
def target(y):
    return center(y[2:17]-y[1]).transpose(1,0,2)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def predict(fit,new,train_logits):
    y=target(train_logits).astype(float).reshape(len(fit[0]),-1)
    n=len(y);m=len(new[0])
    mu=y.mean(0)
    train=np.arange(n)
    out={'mean':np.tile(mu,(m,1))}
    gram={}
    for i,(a,b)in enumerate(zip(fit,new)):
        x=unit(np.concatenate([a,b]).astype(float)-a.mean(0,dtype=float))
        gram[i]=x@x[:n].T
    def ridge(name,g,local=False):
        base=np.tile(mu,(m+n,1))
        if local:
            ref=gram[0].copy()
            ref[train,train]=-10;ref[train,train^1]=-10
            nb=np.argpartition(-ref,15,axis=1)[:,:16]
            base=y[nb].mean(1)
        out[name]=base[n:]+g[n:]@np.linalg.solve(g[:n]+.6*np.eye(n),y-base[:n])
    ridge('length',gram[4]);ridge('embedding',gram[0])
    ridge('name8',gram[1])
    g=sum(gram[j]for j in range(4))/4
    ridge('global',g);ridge('local',g,True)
    return {k:v.reshape(m,15,11).astype('f') for k,v in out.items()}

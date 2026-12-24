"""Clustered inference and predictions evaluated from archived scores only."""
from p4609_panel import *
import numpy as np
B=P/'p4612'
U=P/'p4611'
A=P/'p4602'
q=read(R/'qwen.json')
rng=np.random.default_rng(4612)
def valid(k):
    d=B/k
    for p,h in read(d/'done.json').items():assert sha(d/p)==h,p
    return d
def ci(x,alpha=.05):
    return np.quantile(x,[alpha/2,1-alpha/2],axis=0).T.tolist()
def stat(x,labels=None,alpha=.05):
    x=np.array(x,dtype=float)
    if len(x)==0:return None
    if labels is not None:x=np.stack([x[labels==g].mean(0)for g in np.unique(labels)])
    bt=x[rng.integers(len(x),size=(8000,len(x)))].mean(1)
    return dict(n=len(x),avg=x.mean(0).tolist(),interval=ci(bt,alpha))
def margins(v,labels):
    gold=np.broadcast_to(labels,v.shape[:-1])
    return np.take_along_axis(v,gold[...,None],axis=-1)[...,0]-np.where(np.arange(11)==gold[...,None],-np.inf,v).max(-1)
def cd(x,labels):
    m=margins(x.astype(float),labels)
    u=m[...,1:]-m[...,:1]
    a=u[...,[0,1],[0,1]];b=u[...,[1,0],[0,1]]
    return np.stack([.5*(a+b),.5*(a-b)],-1)
def arms():
    d=valid('cross1')
    doc=read(d/'info.json');ids=doc['ids']
    x=np.load(d/'data.npz')['scores']
    lab=np.array([q['pairs'][i]['new']for i in ids])
    old=np.array([q['pairs'][i]['gold']for i in ids])
    v=cd(x,lab[:,None,None])
    c=v.mean((1,3))
    e=v-v[:1]
    ok=(x[0,:,:,:,0].argmax(-1)==old[:,None]).all((0,2))
    out=dict(passmask=ok.tolist(),arms={},groups={})
    for i,k in enumerate(doc['arms']):
        out['arms'][k]=dict(mean=c[i].mean(0).tolist(),delta=stat(c[0]-c[i]),clean=stat((c[0]-c[i])[ok]),rms=np.sqrt((e[i]**2).mean((0,1,2))).tolist(),
                flips=int((x[i,:,:,:,0].argmax(-1)!=x[0,:,:,:,0].argmax(-1)).sum()),pos=int((c[0,:,1]>c[i,:,1]).sum()))
    for a,k in enumerate(['bg','name','post']):
        # Positive loss, positive rescue. Error of simple additive Q,K decomposition.
        changes=np.stack([c[0]-c[a+3],c[a+6]-c[1],c[0]-c[11+a],c[0]-c[14+a],c[11+a]+c[14+a]-c[a+3]-c[0]],1)
        out['groups'][k]=dict(full=stat(changes[:,:,1],alpha=.05/3),eligible=stat(changes[ok,:,1],alpha=.05/3),C=stat(changes[:,:,0]))
    out['interaction']=stat(c[9]+c[10]-c[1]-c[0])
    out['eligible_interaction']=stat((c[9]+c[10]-c[1]-c[0])[ok])
    write(B/'cross.json',out)
    for k,a in out['arms'].items():print(k,*[round(v,5) for v in a['mean']],a['flips'],a['pos'])
    for k,a in out['groups'].items():print(k,a['eligible'])
    return v,ok
def evaluate(v,ok):
    tr=valid('train1');te=valid('test1')
    lock=read(B/'lock.json')
    assert lock['pred']==sha(B/'forecast.npz') and lock['train']==sha(tr/'done.json')
    f=np.load(B/'forecast.npz')
    o=np.load(te/'obs.npz');X=o['scores'];truth=o['att']
    labels=np.array([u['new']for u in q['pairs']])
    old=np.array([u['gold']for u in q['pairs']])
    allok=(X[:,:,:,0].argmax(-1)==old[:,None])
    idx=f['ids']
    assert np.array_equal(np.load(te/'e.npy'),np.load(tr/'e.npy'))
    result=dict(eligible=allok.tolist())
    def compare(e):
        # per-family MSE: method x family x target.
        ix=rng.integers(e.shape[1],size=(8000,e.shape[1]))
        bs=np.sqrt(e[:,ix].mean(2))
        return dict(rms=np.sqrt(e.mean(1)).tolist(),vsMean=ci(bs[0]-bs[3]),vsBag=ci(bs[2]-bs[3]),vsLength=ci(bs[1]-bs[3]),vsZero=ci(bs[-1]-bs[3]))
    for j,mode in enumerate(['parallel','transfer']):
        out={}
        # 2 templates x 32 families x 4 questions x 33 blocks x 40 heads x 6 readings
        pred=f['att'][j].astype(float)
        for k,z,y in [('levels',pred,truth),('within',pred[:,:,idx,0]-pred[:,:,idx,1],truth[:,idx,0]-truth[:,idx,1]),
                ('natural',f['cd'][j],cd(X[:,:,:2],labels[:,None,None])),('loss',f['loss'][j],v[0]-v[1])]:
            err=np.concatenate([z-y,-y[None].astype(float)])**2
            mse=err.mean(tuple(i for i in range(1,err.ndim-1)if i!=2))
            out[k]=compare(mse)
            good=(allok.all((0,2)) if k=='levels'else (allok[:,:,:2].all((0,2)) if k=='natural'else ok))
            out[k+'Pass']=compare(mse[:,good])
        result[mode]=out
        for k in ['levels','within','natural','loss']:print(mode,k,np.round(out[k]['rms'],5))
    write(B/'evaluation.json',result)
if __name__=='__main__':
    check_write(B,1<<26);evaluate(*arms())

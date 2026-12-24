"""Offline readout. Bootstrap whole families for Qwen and whole objects for GLM."""
from p4611_base import *
from p4611_forecast import targets,axes
rng=np.random.default_rng(4611)
def rms(x):return float(np.mean(x**2)**.5)
def ci(x):return np.quantile(x,[.025,.975],axis=0).T.tolist()
def margin(x,labels):
    assert x.shape[-1]==11
    y=np.broadcast_to(labels,x.shape[:-1])
    a=np.take_along_axis(x,y[...,None],axis=-1)[...,0]
    return a-np.where(np.arange(11)==y[...,None],-np.inf,x).max(-1)
def glm(d):
    path=verify(d)
    info=read(path/'info.json'); xx=np.load(path/'scores.npy').astype(float)
    meta=read(U/'joint.json')['joint']
    assert info['idx']==sum([r['indices'] for r in meta],[])
    obj=np.array([r['obj']for r in meta])
    gold=np.repeat([r['gold']for r in meta],4)
    m=margin(xx,gold)
    assert np.all(m[0]>0)
    diff=m-m[:1];flip=xx.argmax(-1)!=gold
    out=dict(info=info,arms={},contrast={},nobj=len(set(obj)),base_min=float(m[0].min()))
    for i,k in enumerate(info['names']):
        out['arms'][k]=dict(rms=rms(diff[i]),mean=float(diff[i].mean()),flips=int(flip[i].sum()),fact_flips=int(flip[i].reshape(-1,4).any(-1).sum()))
    by=np.unique(obj)
    cnt=np.stack([(obj==s).astype(int) for s in by])
    mat=cnt[rng.integers(len(by),size=(8000,len(by)))].sum(1)
    boot=np.sqrt(mat@((diff**2).reshape(len(m),-1,4).mean(2)).T/mat.sum(1,keepdims=True))
    for a in [1,10]:
        out['contrast'][str(a)]=dict(kminusv=ci(boot[:,a+4]-boot[:,a+5]),interaction=rms(m[a+6]-m[a+4]-m[a+5]+m[a]))
    out['joint']=rms(diff[9]-diff[1]-diff[10])
    write(B/'glm.json',out)
def forecast(y,d):
    r=read(d/'freeze.json')
    assert r['pred']==sha(d/'prediction.npz')
    X=np.load(d/'prediction.npz')['pred'].reshape(4,32,2,4)
    x=np.concatenate([X,np.zeros_like(X[:1])])
    err=x[:,24:]-y[None,24:]
    mse=(err**2).mean(2)
    z=np.sqrt(mse[:,rng.integers(8,size=(8000,8))].mean(2))
    return dict(rms=np.sqrt(mse.mean(1)).tolist(),vs=[ci(z[i]-z[3])for i in [0,1,2,4]],means=y[24:].mean((0,1)).tolist())
def qwen(d,f):
    path=verify(d);fr=verify(f);info=read(path/'inputs.json')
    assert info['lock']==sha(fr/'freeze.json')
    z=np.load(path/'all.npz');x=z['scores'].astype(float)
    pairs=read(R/'qwen.json')['pairs']
    lab=np.array([r['new']for r in pairs])
    m=margin(x,lab[:,None,None])
    gain=m[...,1:]-m[...,:1]
    y=targets(gain[0],gain[1])
    cd=np.stack([axes(q)for q in gain])
    e=cd-cd[:1]
    np.testing.assert_allclose((e**2).sum(-1).mean((1,2)),((gain-gain[:1])**2).mean((1,2,3)),atol=1e-10)
    scores=x.argmax(-1)
    flips=scores[:,:,:,0]!=scores[0,:,:,0]
    pred=forecast(y,fr)
    out=dict(prediction=pred,arms={},comparisons={})
    for i,name in enumerate(info['arms']):
        c,a=cd[i].transpose(2,0,1)
        out['arms'][name]=dict(meanC=float(c.mean()),meanD=float(a.mean()),C=rms(e[i,...,0]),D=rms(e[i,...,1]),response=rms(gain[i]-gain[0]),
            flips=int(flips[i].sum()),rawMargin=rms(m[i,...,0]-m[0,...,0]),positive=int((a>0).all(-1).sum()),
            taught=int((m[i,:,[0,1],[1,2]]>0).sum()),neighborChange=int((scores[i,:,[1,0],[1,2]]!=scores[i,:,[1,0],0]).sum()))
    sq=(e**2).mean(2)
    boot=sq[:,rng.integers(32,size=(8000,32))].mean(2)
    both=np.sqrt(boot.sum(-1))
    for i,j in [(2,3),(6,3),(9,10),(11,12),(12,13),(14,15)]:
        k=info['arms'][i]+' minus '+info['arms'][j]
        out['comparisons'][k]=dict(rms=ci(both[i]-both[j]),components=ci(np.sqrt(boot[i])-np.sqrt(boot[j])))
    def err(v):return [rms(v[...,i])for i in [0,1]]
    out['nonadditive']=dict(KV=err(e[4]-e[2]-e[3]+e[1]),PV=err(e[7]-e[6]-e[3]+e[1]),time=err(e[4]-e[9]-e[10]+e[1]),region=err(e[4]-e[11]-e[12]-e[13]+2*e[1]))
    np.savez(B/'paired.npz',gain=gain,cd=cd,truth=y,errors=e)
    write(B/'qwen.json',out)
if __name__=='__main__':
    check_write(B,1<<25)
    if sys.argv[1]=='glm':glm(sys.argv[2])
    else:qwen(*sys.argv[2:4])

"""Independent reconstruction of paired estimands and family bootstrap."""
from p4609_panel import *
import numpy as np
B=P/'p4610'
def mean(x):return float(np.mean(x))
def rms(x):return float(np.mean(np.square(x))**.5)
def dist(x):return np.quantile(x,[.1,.5,.9]).tolist()
def ci(a):
    return np.quantile(a,[.025,.975],axis=0).T.tolist()
def boot(x):
    return ci(np.random.default_rng(4610).choice(x,(8000,len(x))).mean(1))
def stats(score,unit,names):
    labels=[r['new']for r in read(R/'qwen.json')['pairs']]
    mar=np.stack([score[:,i,...,j]-np.delete(score[:,i],j,-1).max(-1)for i,j in enumerate(labels)],1)
    changes=mar[:,:,:,1:]-mar[:,:,:,:1]
    same=(changes[:,:,0,0]+changes[:,:,1,1])/2
    other=(changes[:,:,0,1]+changes[:,:,1,0])/2
    err=changes-changes[:1]
    overall=(err**2).mean((2,3))
    row={}
    for i,name in enumerate(names):
        dev=overall[1]**.5-overall[i]**.5
        row[name]=dict(unit=mean(unit[i]),base_flips=int((score[i,:,:,0].argmax(-1)!=score[0,:,:,0].argmax(-1)).sum()),
            base_rms=rms(mar[i,:,:,0]-mar[0,:,:,0]),self=mean(same[i]),other=mean(other[i]),
            response_rms=rms(err[i]),advantage_over_knock=mean(dev),ci=boot(dev),effect=changes[i].tolist())
    return row
def forecasts():
    f=B/'lock1';d=B/'end1'
    assert read(f/'freeze.json')['pred']==sha(f/'prediction.npz')
    assert read(d/'inputs.json')['lock']==sha(f/'freeze.json')
    pred=np.load(f/'prediction.npz')
    x=np.load(d/'scores.npy')[640:].astype('d')
    q=np.load(d/'observed.npz')
    labels=[r['new']for r in read(R/'qwen.json')['pairs'][24:]]
    truth=[]
    for i,k,j,r,n in pred['cases']:
        assert j//16==i
        z=labels[i];h=x[j];m=h[:,z]-np.delete(h,z,-1).max(1)
        truth.append([q['D'][j,k],q['K'][j,k],m[1+k]-m[0]])
    truth=np.array(truth)
    assert np.isfinite(truth).all()
    err=pred['pred']-truth
    e=(err**2).reshape(4,8,14,3).mean(2)
    resample=np.random.default_rng(4610).integers(8,size=(8000,8))
    z=e[:,resample].mean(2)**.5
    y=truth.reshape(8,2,7,3)
    p=pred['pred'].reshape(4,8,2,7,3)
    def gap(a):return a[...,0:2,:].mean(-2)-a[...,2:4,:].mean(-2)
    np.save(B/'actual.npy',truth)
    return dict(rms=(e.mean(1)**.5).tolist(),improvement=[ci(v-z[-1])for v in z[:-1]],means=truth.mean(0).tolist(),gaprms=np.sqrt(np.mean((gap(p)-gap(y))**2,(1,2))).tolist(),
        gap0=np.sqrt(np.mean(gap(y)**2,(0,1))).tolist(),slope_raw=rms(truth[:,1]-truth[:,2]),zero=rms(truth[:,2]),rawSign=mean(np.sign(truth[:,1])==np.sign(truth[:,2])))
def run():
    check_write(B,2**24)
    t=np.load(B/'trace1/full.npz');e=t['energy']
    sh=e[:,:,5,0]/e[:,:,5].sum(-1)
    half=(np.median(sh[:,:48],1)>.5).nonzero()[0]
    trace=dict(first=half.tolist(),norm=np.sqrt(e[:,0,:,0]).tolist(),med=np.median(sh.reshape(40,5,64),2).tolist(),
        third=np.median((e[:,:,5,2]/e[:,:,5].sum(-1)).reshape(40,5,64),2).tolist(),
        flips=(t['scores'].argmax(-1)!=t['scores'][0].argmax(-1)).sum((1,2)).tolist())
    m=np.load(B/'lead1/micro.npz');x=m['track']
    tr=B/'triple1';v=np.load(tr/'out.npz')['unit'];a=np.load(tr/'b6.npz')
    b=np.load(B/'test1/forecast.npz');y=np.load(B/'test1/truth.npy')
    assert sha(B/'test1/forecast.npz')==read(B/'test1/seal.json')['sha']
    assert len(set(np.concatenate([m['tokens'],a['tokens'],b['tokens']])))==384
    med=lambda x:np.median(x,1).tolist()
    micro=dict(first=dist(x[6,0,:,0,7]),repeat=dist(x[6,0,:,2,7]),single_err=float(m['single'].max()),
        b6=med(x[6,:,:,0,7]),b19=med(x[19,:,:,0,8]),b6parts=np.median(a['parts'],0).tolist(),
        gain=dist(a['ratio']),branch=np.median(m['branches'],0).tolist(),triple=med(v),rep=med(y),
        near=[(abs(w-w[-1])<.1*abs(w[-1])).sum(1).tolist()for w in [v,y]],
        b6test=med(b['upstream']),perArmMRE=med(abs((b['pred']-y)/y)),
        rms=rms(y-b['pred']),constant=rms(y-np.median(v[-1])),natural_rms=rms(y[-1]-b['pred'][-1]),natural_constant=rms(y[-1]-np.median(v[-1])))
    d=B/'end1'
    scores=np.load(d/'scores.npy')[:640].reshape(10,32,2,3,11).astype('d')
    r=stats(scores,np.load(d/'states.npy')[:640,1].reshape(10,64),read(d/'inputs.json')['arms'])
    out=dict(trace=trace,micro=micro,index=r,forecast=forecasts())
    if (B/'transfer1/done.json').exists():
        src=np.load(B/'transfer1/transfer.npz')
        out['entry']=stats(src['scores'].astype('d'),src['state'].reshape(6,64),['base','ko','single','triple','borrow','reflect'])
    write(B/'results.json',out)
    print(out['forecast']);print(micro)
    for arm in ['index','entry']:
        if arm in out:
            for k,w in out[arm].items():print(arm,k,*[round(w[v],4)for v in ['unit','base_flips','self','other','response_rms']],np.round(w['ci'],3))
if __name__=='__main__':run()

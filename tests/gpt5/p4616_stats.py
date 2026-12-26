from p4609_panel import *
import numpy as np
Z=P/'p4616';A=P/'p4602';T=P/'p4615'
orig=read(A/'panel.json');fam=[p['family']for p in read(R/'qwen.json')['pairs']]
families=np.array([fam.index(p['family']) for p in orig['pairs']]);test=np.flatnonzero(families>=12)
def valid(d):
    p=Z/d
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    return p
def avg(v,idx):
    return np.stack([v[families[idx]==f].mean(0)for f in np.unique(families[idx])])
def boot(n):return np.random.default_rng(4616).integers(n,size=(8000,n))
def ci(v,idx,alpha=.05):
    u=avg(v,idx)
    if len(u)<3:return [u.mean(0).tolist(),None,None]
    return np.array([u.mean(0),*np.quantile(u[boot(len(u))].mean(1),[alpha/2,1-alpha/2],axis=0)]).T.tolist()
def summary(v,idx):return avg(v,idx).mean(0).tolist()
def center(y):return y-y.mean(-1,keepdims=True)
def sq(v):return (v**2).mean(-1)
def base():
    raw=np.load(Z/'capture1/base.npy')
    g=np.array([v['gold'] for v in orig['pairs']]);n=np.array([v['new'] for v in orig['pairs']])
    return raw,g,n,(raw[:,2:10].argmax(-1)==g[:,None]).all(1)
def compare(p,y,idx):
    e=avg(((p[:,idx]-y[None,idx])**2).mean(2).transpose(1,0,2),idx)
    rmse=np.sqrt(e.mean(0))
    def test(k):
        b=np.sqrt(e[boot(len(e))].mean(1))
        return np.array([rmse[k]-rmse[-1],*np.quantile(b[:,k]-b[:,-1],[.025,.975],axis=0)]).T.tolist()
    return dict(n=len(idx),nf=len(e),rms=rmse.tolist(),vsZero=test(0),vsLength=test(1),vsLex=test(2))
def forecast():
    check_write(Z,1<<23)
    d=valid('capture1');lock=read(Z/'lock.json')
    assert lock['time']<read(d/'plan.json')['start']
    f=np.load(Z/'pred.npz')
    assert np.array_equal(f['fold'],families%4)
    raw,g,n,ok=base()
    match=ok&(raw[:,:2].argmax(-1)==g[:,None]).all(1)
    k=np.load(d/'kernel.npy').astype(float)
    l=(k[:,0]+k[:,1])/2
    y=(l[:,2:10:2]-l[:,3:10:2]).reshape(101,2,2)/2
    # Direct four-term check and a separate non-predictive old-reference diagnostic.
    manual=np.array([[(k[:,0,j]-k[:,0,j+1]+k[:,1,j]-k[:,1,j+1])/4 for j in [2,4]],[ (k[:,0,j]-k[:,0,j+1]+k[:,1,j]-k[:,1,j+1])/4 for j in [6,8]]]).transpose(2,0,1)
    assert abs(manual-y).max()<1e-6
    p=f['prediction'];old=f['old']
    metrics={}
    for key,idx in [('all',np.arange(101)),('base_correct',np.flatnonzero(match)),('hold',test),('holdPass',test[ok[test]])]:
        metrics[key]=compare(p,y,idx)
        metrics[key]['oldLabelOracle']=np.sqrt(avg(((old-y)**2).mean(1)[idx],idx).mean(0)).tolist()
        metrics[key]['sign']=summary(((p[-1,idx]*y[idx]>0)+.5*(p[-1,idx]==0)).mean(1),idx)
    evaldoc=dict(answers=int((raw[test,2:10].argmax(-1)==g[test,None]).sum()),correct=int(ok[test].sum()),old_vs_strongest=int((np.where(np.eye(11)[n][:,None],-np.inf,raw[:,:10]).argmax(-1)==g[:,None]).sum()),metrics=metrics)
    write(Z/'forecast.json',evaldoc);np.save(Z/'true_M.npy',y)
    print(evaldoc['answers'],evaldoc['correct'],evaldoc['old_vs_strongest'])
    print('all',metrics['all'],'hold',metrics['hold'])
if __name__=='__main__':forecast()

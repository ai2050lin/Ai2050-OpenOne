"""Same-node audit from archived logits, including dates, folds and null checks."""
from p4609_panel import *
import numpy as np
B=P/'p4612'
def gain(x,label):
    z=x.astype(float)
    m=z[...,label]-np.delete(z,label,-1).max(-1)
    r=m[...,1:]-m[...,:1]
    return np.stack([.25*r.sum((-1,-2)),.25*(r[...,0,0]-r[...,1,0]+r[...,1,1]-r[...,0,1])],-1)
def run():
    check_write(B,1<<22)
    phases=['train1','test1','cross1','alias1','ablate1','freeze1']
    logged={}
    for phase in phases:
        d=B/phase;plan=read(d/'plan.json')
        assert plan['seal']==sha(B/'seal.json')
        for name,h in read(d/'done.json').items():assert sha(d/name)==h,name
        files={'train1':'bank','test1':'bank','cross1':'cross','alias1':'alias','ablate1':'ablate','freeze1':'frozen'}
        for k in ['base','bank',files[phase]]+(['alias']if phase=='freeze1'else []):
            path=Path(__file__).with_name('p4612_'+k+'.py')
            assert sha(path)==plan['code'][path.name]
        logged[phase]=plan['start']
    lock=read(B/'lock.json')
    assert logged['test1']>lock['time']>logged['train1']
    assert lock['code']==sha(Path(__file__).with_name('p4612_forecast.py')) and lock['pred']==sha(B/'forecast.npz')
    f=np.load(B/'forecast.npz')
    fold=f['fold'];q=read(R/'qwen.json')
    assert len(set(k['family'] for k in q['pairs']))==len(fold)
    # Independent dual solve, zero feature-specific tuning
    target=np.load(B/'train1/obs.npz')['att'].reshape(2,128,-1).astype(float)
    pred=f['att'][0,3].reshape(2,128,-1);pe=[]
    K=f['K'][3]
    for i in range(4):
        use=np.repeat(fold!=i,4);x=np.ix_(use,use)
        for k in range(2):
            u=target[k,use];mu=u.mean(0)
            val=K[~use][:,use]@np.linalg.solve(K[x]+.1*np.eye(len(u)),u-mu)+mu
            pe.append(float(abs(val-pred[k,~use]).max()))
    assert max(pe)<1e-5
    info=read(B/'cross1/info.json');case=read(B/'cross.json')
    ids=info['ids'];ok=np.array(case['passmask'])
    def items(branch):
        X=np.load(B/branch/'data.npz')['scores']
        return np.stack([gain(X[:,:,j],q['pairs'][i]['new'])for j,i in enumerate(ids)],2)
    c=items('cross1');a=items('ablate1')
    assert np.allclose(c.mean((1,2)),np.array([r['mean']for r in case['arms'].values()]))
    ds=c[0]-c[4];gap=ds.mean(0)[:,1]
    crit=c[12]+c[15]-c[4]-c[0]
    v=read(B/'ablate.json')['ok']['arms']
    assert np.allclose(a[:,:,ok].mean((1,2)),[u['CD']for u in v.values()])
    r=read(B/'alias1/check.json');pair=read(P/'p4602/panel.json')['pairs']
    y=np.load(B/'alias1/data.npz')['scores']
    z=np.load(B/'freeze1/scores.npy')
    rec=np.stack([gain(y[:,j],pair[i]['new'])for j,i in enumerate(r['pairs'])],1)
    assert np.allclose(rec,np.load(B/'alias_detail.npz')['values'].mean(-2))
    ix=np.array(read(B/'alias.json')['ok'])
    fam=np.array([pair[i]['family']for i in r['pairs']])
    both=np.stack([gain(z[:,j],pair[i]['new'])for j,i in enumerate(r['pairs'])],1)
    for j,k in enumerate(['dynamic','fixed','opposite','delta']):
        gap2=both[2*j+1]-both[2*j+2]
        est=np.mean([gap2[(fam==a)&ix,:,1].mean(0)for a in set(fam[ix])],0)
        assert np.allclose(est,read(B/'direction.json')['eligible'][k]['avg'])
    u=np.load(B/'test1/obs.npz')['att'].astype(float)
    calc=np.log(np.exp(u[...,:3]).sum(-1))
    assert abs(u[...,3]-calc).max()<.002
    p=1/(1+np.exp(calc-u[...,4]))
    assert abs(u[...,5]-p).max()<.002
    j=ids.index(4)
    report=dict(logs=logged,lock=lock['time'],max_pred=max(pe),identity=float(abs(u[...,3]-calc).max()),mass=float(abs(p-u[...,5]).max()),
        gains=int((np.prod(c.shape[:-1])+np.prod(a.shape[:-1])+np.prod(rec.shape[:-1])+np.prod(both.shape[:-1]))*4),
        example=c[:,:,j].mean(1).tolist(),name_loss_per_template=ds[:,ok,1].mean(1).tolist(),positive=int((gap[ok]>0).sum()),n=int(ok.sum()),
        negative=[q['pairs'][ids[i]]['family']for i in np.where(ok&(gap<0))[0]],interaction_median=float(np.median(crit[:,ok,1].mean(0))),
        near=(c[0]-c[12])[:,ok,1].mean(0).tolist(),eligible=int(np.array(read(B/'evaluation.json')['eligible']).all((0,2)).sum()))
    write(B/'audit.json',report)
    print(report)
if __name__=='__main__':run()

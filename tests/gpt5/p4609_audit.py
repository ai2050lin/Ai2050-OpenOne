"""Second scoring route. Does not use primary scoring indices or helpers."""
from p4609_panel import *
import csv, numpy as np
def terms(x):
    y=x[:,4];train=x[:,0]<24
    role=np.eye(3)[x[:,2].astype(int)]
    w={}
    for name,ii in [('base',[]),('AD',[6,7]),('A',[6]),('D',[7]),('K',[5])]:
        Z=np.c_[role,x[:,ii]]
        v=np.linalg.pinv(Z[train])@y[train]
        loss=(Z[~train]@v-y[~train])**2
        w[name]=loss.reshape(8,-1).mean(1)
    rng=np.random.default_rng(4609);boot=rng.integers(0,8,(8000,8))
    def stat(name):
        diff=w[name]**.5-w['AD']**.5
        z=np.sqrt(w[name][boot].mean(1))-np.sqrt(w['AD'][boot].mean(1))
        return dict(better=int((diff>0).sum()),delta=float(w[name].mean()**.5-w['AD'].mean()**.5),ci=np.quantile(z,[.025,.975]).tolist())
    return {k:stat(k)for k in ['base','A','D','K']}
def main(tag,g,a,e):
    d=read(R/(tag+'.json'))
    for stage in [e,g,a]:
        p=R/stage
        for k,h in read(p/'done.json').items():assert sha(p/k)==h
    after=np.load(R/a/'edit.npz')['after'].astype('d')
    before=np.load(R/g/'base.npy').astype('d')
    pred=np.load(R/g/'predict.npz');k=pred['metrics'][:,0].astype(float)
    v=read(R/a/'inputs.json');assert v['forecast']==sha(R/g/'predict.npz')
    with (R/f'{tag}-directions.csv').open(encoding='utf-8-sig')as file:r=list(csv.DictReader(file))
    dev=0;num=0
    for w in r:
        i=int(w['i']);side=int(w['side'])
        if w['arm']=='bias':continue
        arm=['none','right','wrong','sham','drop','swap'].index(w['arm'])
        c,src=v['arms'][arm]
        z=d['pairs'][i]['new']
        old=before[i,c];new=after[i,arm,side]
        def mg(x):return x[:,z]-np.sort(x[:,np.arange(11)!=z],axis=1)[:,-1]
        delta=mg(new)-mg(old)
        roles=d['rows'][i*16:i*16+16]
        target=np.array([row['id']==w['target'] and row['q']!=2 for row in roles])
        alt=np.array([row['form']==1 and row['q']in (1,3)for row in roles])
        train=next(l for l,u in enumerate(roles)if u['id']==w['target']and u['q']==0 and u['form']==0)
        assert target.sum()==6 and (alt&target).sum()==2
        assert int(w['target6'])==int((new[target].argmax(1)==z).sum())
        assert int(w['protect'])==int((new[~target].argmax(1)!=before[i,0,~target].argmax(1)).sum())
        dev=max(dev,abs(float(w['J'])-(delta[alt&target].mean()-delta[alt&~target].mean())))
        if arm<4:
            q=6*k[i,src,:,train]/k[i,src,train,train]
            dev=max(dev,float(abs(q-pred['pred'][i,arm,side]).max()))
        num+=1
    assert num==384 and dev<.001
    sim=pred['hs8']
    def alignment(z):
        # Both within-name pairs minus crossed pairs on the two original flower prompts.
        return (z[:,:,0,3]+z[:,:,6,9]-z[:,:,0,9]-z[:,:,6,3])/2
    ang=alignment(sim)
    x=np.loadtxt(R/f'{tag}-effects.csv',delimiter=',',skiprows=1)
    v=terms(x)
    return dict(rows=num,maxdev=dev,heldout=v,hs8_means=ang.mean(0).tolist(),hs8_right_gt_wrong=int((ang[:,1]>ang[:,2]).sum()),
        maxDense=max(read(R/a/'check.json')['dense']),liveBaseline=read(R/a/'check.json')['rollback'])
if __name__=='__main__':
    check_write(R,2**24)
    out={}
    for tag,g,a,e in [('glm','gg1','ga1','ge1'),('qwen','qg2','qa1','qe1')]:
        if (R/a/'done.json').exists():out[tag]=main(tag,g,a,e);print(tag,out[tag],flush=True)
    write(R/'audit.json',out)

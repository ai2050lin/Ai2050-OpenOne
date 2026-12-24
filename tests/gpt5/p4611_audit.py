"""Independent CPU readout from raw logits; paired, family-level rechecks."""
from p4609_panel import *
import numpy as np
B=P/'p4611'
v=read(R/'qwen.json')
rng=np.random.default_rng(4611)
def summarise(x):
    if not len(x):return None
    return [float(x.mean()),*np.quantile(x[rng.integers(0,len(x),(8000,len(x)))].mean(1),[.025,.975]).tolist()]
def one(y,label):
    z=y.astype(float)
    return z[...,label]-np.delete(z,label,-1).max(-1)
def responses(x,ii,index=1):
    # Independent recomputation per direction
    all=[]
    for j,i in enumerate(ii):
        m=one(x[:,j],v['pairs'][i]['new'])
        w=np.zeros((len(x),2,2))
        for k in range(2):
            u=m[:,:,index+k]-m[:,:,0]
            w[:,k,0]=(u[:,0]+u[:,1])*.5
            w[:,k,1]=(u[:,k]-u[:,1-k])*.5
        all.append(w)
    return np.stack(all,1)
def probe():
    d=np.load(B/'q1/all.npz')
    r=read(B/'early1/rows.json')[-64:]
    tw=read(B/'twin1/check.json')['pairs']
    p=d['before'][:,0,:,:,:,0]
    q=d['after'][:,0,:,:,:,0].reshape(20,64,3,40,-1)
    P=np.concatenate([p,q[:,:,0]])
    assert np.isfinite(P).all()
    rows=[]
    for l,z in enumerate(P):
        u=np.stack([z[i,:,len(t['ids'])-2] for i,t in enumerate(r)])
        a,b=u[::2][tw],u[1::2][tw]
        pre=np.array([np.max(abs(z[i*2,:,:r[i*2]['start']-1]-z[i*2+1,:,:r[i*2]['start']-1])) for i in tw])
        rows.append(dict(block=l+7,mean=float(u.mean()),min_head=float(u.mean(0).min()),max_head=float(u.mean(0).max()),within=float(abs(a-b).mean()),prefix=float(pre.max())))
    return rows
def twins(tag):
    d=B/tag
    meta=read(d/'check.json')
    idx=meta['pairs']
    x=np.load(d/'scores.npy')
    c=responses(x,idx*(x.shape[1]//24))
    m=c.reshape(len(x),-1,24,2,2).mean(-2)
    gold=np.array([v['pairs'][i]['gold']for i in idx])
    initial=x[:,:,:,0].argmax(-1).reshape(len(x),-1,24,2)
    eligible=(initial[0]==gold[:,None]).all(-1)
    def evaluate(z,ok):
        result={}
        for i,k in enumerate(meta['names']):
            result[k]=dict(C=float(z[i,:,0].mean()),D=float(z[i,:,1].mean()),drop=summarise(z[0,:,1]-z[i,:,1]),eligibleDrop=summarise((z[0,:,1]-z[i,:,1])[ok]),wins=int((z[0,:,1]>z[i,:,1]).sum()))
        result['den_minus_score']=summarise(z[6,:,1]-z[7,:,1])
        return result
    return dict(eligible=eligible.sum(1).tolist(),joint=int(eligible.all(0).sum()),flips=(initial!=initial[:1]).sum((2,3)).tolist(),
                arms=evaluate(m.mean(1),eligible.all(0)),templates=[evaluate(m[:,i],eligible[i])for i in range(m.shape[1])])
def run():
    check_write(B,1<<22)
    for stage in ['early1','q1','glm3','twin1','dose1','src1','rep1']:
        d=B/stage
        for k,h in read(d/'done.json').items():assert sha(d/k)==h
        for k,h in read(d/'plan.json')['code'].items():assert sha(B.parent.parent/k)==h,k
        assert sha(B/'seal.json')==read(d/'plan.json')['seal']
    info=read(B/'q1/inputs.json')
    assert info['lock']==sha(B/'early1/freeze.json')
    x=np.load(B/'q1/all.npz')['scores']
    check=responses(x,list(range(32)))
    cd=np.load(B/'paired.npz')['cd']
    assert np.array_equal(cd,check)
    re=read(B/'qwen.json')['arms']
    assert all(np.isclose(re[k]['response'],np.sqrt(((check[i]-check[0])**2).sum(-1).mean())) for i,k in enumerate(info['arms']))
    src=np.load(B/'src1/scores.npy')
    source=[]
    for j in [1,3,5]:
        c=responses(src,list(range(32)),j)
        source.append(dict(naturalD=summarise(c[0,:,:,1].mean(1)),lateD=summarise(c[-1,:,:,1].mean(1))))
    y=np.load(B/'glm3/scores.npy')
    truth=np.array([r['gold'] for r in read(P/'p4610/joint.json')['joint']]).repeat(4)
    dev=np.stack([one(y[:,i],h)for i,h in enumerate(truth)],1)
    e=np.sqrt(((dev-dev[:1])**2).mean(1))
    assert np.allclose(e,[a['rms']for a in read(B/'glm.json')['arms'].values()])
    g=read(B/'early1/freeze.json')
    assert sha(B/'early1/prediction.npz')==g['pred']
    f=np.load(B/'early1/prediction.npz')
    test=np.r_[48:64,112:128,128:192]
    assert not set(test)&set(f['train'])
    tr=f['X'][f['train']];sd=tr.std(0)
    v0=(f['X'][-16:]-tr.mean(0))/np.where(sd>1e-7,sd,1)
    a=np.clip(v0,-4,4);a[:,sd<=1e-7]=0
    assert np.allclose(f['pred'][3,-16:],a@f['33']+f['Y'].mean(0))
    valid=(x[0,:,:,0].argmax(-1)==np.array([r['gold']for r in v['pairs']])[:,None])
    ret=dict(natural=int(valid.sum()),qwen_changes=int(x.size//11*2/3),glm_margins=int(dev.size),source=source,
             train=g['time'],clip_count=(abs(v0)>4).sum(0).tolist(),first=twins('twin1'),retest=twins('rep1'),attention=probe())
    write(B/'audit.json',ret)
    print(ret['source'],ret['clip_count'])
    for k in ['first','retest']:
        r=ret[k];print(k,r['eligible'],r['joint'],r['flips'][5],r['arms']['den_minus_score'])
        for name,arm in r['arms'].items():
            if name in ['base','all','score','den']:print(name,arm)
if __name__=='__main__':run()

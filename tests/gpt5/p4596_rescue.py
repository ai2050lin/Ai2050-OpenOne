"""Post hoc: replace subsets of estimated hs20 with real states, crossed by source."""
from p4596_refine import *
arms96=['question','name','questionTail','questionPrefix']
@t.inference_mode()
def recover(p,d):
    r=Model96(p,d,'test');dt=D/'test1/local'
    x=r.x;pre=x[:32].clone()
    for l in range(20):
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),pre)
        r.log('prefix B'+str(l),l+1,41)
    x[:,:5]=pre[0,:5]
    real=t.as_tensor(raw(dt,20).copy(),device='cuda')
    pred=t.as_tensor(np.load(D/'h20pred.npy'),device='cuda')
    q=t.tensor([[s['a'],s['a'],s['b'],s['b']]for s in r.cc[:330]],device='cuda').flatten()
    m=t.tensor([[s['a'],s['b'],s['a'],s['b']]for s in r.cc[:330]],device='cuda').flatten()
    ques=~r.name;tail=r.pos==r.end[:,None]-1
    out=[];idx=[]
    for j,mask0 in enumerate([ques,r.name,ques|tail,~tail,t.ones_like(ques),t.zeros_like(ques)]):
        x[r.valid]=t.where(mask0[r.valid][:,None],real,pred)
        size=len(q)if j<4 else 96
        y=t.empty((size,r.W,5120),device='cuda')
        for s in range(0,size,48):
            a,b0=q[s:s+48],m[s:s+48]
            y[s:s+48]=t.where(r.name[a,:,None],x[b0],x[a])
        out.append(y);idx.append(r.end[q[:size]]+6)
    for l in range(20,40):
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            for y in out:r.step(L,y)
        r.log('rescue B'+str(l),l+1,41)
    z=[cpu(r.scores(y[t.arange(len(i),device='cuda'),i])).reshape(-1,4,11) for i,y in zip(idx,out)]
    old=np.load(dt/'measure.npz')
    err=max(abs(z[4]-old['y40'][:24]).max(),abs(z[5]-old['cut40'][-1,:24]).max())
    need(err<.0005 and np.isfinite(z[:4]).all(),'endpoints')
    np.savez(d/'rescue.npz',scores=np.stack(z[:4]),arm=arms96,err=err,checks=np.stack(z[4:]))
    r.log('done',41,41)
def launch(tag):
    guard96();valid96('dev1');valid96('test1')
    need(sha(D/'h20pred.npy')==jsonread(D/'seal.json')['inputs']['tests/gpt5/result/p4596/h20pred.npy'],'pred')
    p=initial82(tag)
    need(p['snapshot']==ix['snapshot'] and p['choices']==ix['choices'],'snapshot')
    p.update(phase=4596,parent=PRE95,seed=4561)
    p['design']=dict(docs={k:sha(D/k)for k in ('protocol.md','rescue-plan.md','result.json','test1/local/index.json','seal.json')},arms=arms96,offline=True,precision='FP32')
    for u in ['p4593_base','p4593_gpu','p4595_panel','p4595_gpu','p4595_generate','p4595_score','p4596_field','p4596_generate','p4596_cut','p4596_score','p4596_refine','p4596_rescue']:
        p['code'][u+'.py']=sha(Path(__file__).with_name(u+'.py'))
    p['environment'].update(remainingMiB=1024)
    b.gpu.__globals__['D']=D;b.gpu(p,recover)
def report(tag):
    v=np.load(valid96(tag)/'rescue.npz')
    dr,dt,rr,n,dd,ct,z,p,y=get96()
    g=Family(np.array([rr[n+c['a']]['family'] for c in ct[:330]]))
    res={}
    for k,h in zip(arms96,v['scores']):
        item=scorearm(z['y40'][:330],h,p['mean'][:330],g)
        res[k]=item
        print(k,[item[s]['ci']for s in ['C','M','top']])
    save(D/'rescue.json',res)
if __name__=='__main__':
    if sys.argv[1]!='score':launch(sys.argv[-1])
    report(sys.argv[-1])

"""Exploratory hs20 rank resolution. Reuse the original full field."""
from p4596_score import *
def choose():
    a=jsonread(D/'result.json')['minimum']['pass'];n=int(a.split()[0])
    grid=[0,64,256,1024,2048,5120];lo=grid[grid.index(n)-1]
    if n==5120:return [3072,4096,4608,4864]
    return [lo+i*(n-lo)//5 for i in range(1,5)]
@t.inference_mode()
def refine(p,d):
    r=Model96(p,d,'test');dr=D/'dev1/local';dt=D/'test1/local'
    x=r.x;mu=t.as_tensor(np.load(dt/'basis.npz')['mu'],device='cuda')
    z=t.as_tensor(np.load(dr/'h20.npy'),device='cuda')
    role=t.as_tensor(np.load(dr/'pos.npz')['role'],device='cuda')
    z-=mu[role];G=(z.T@z).double();val,U=t.linalg.eigh((G+G.T)*.5)
    V=U.flip(1).float().contiguous()
    old=t.as_tensor(np.load(dt/'basis.npz')['pc'],device='cuda')
    err=float(abs((V[:,:2048].T@old).diagonal().abs()-1).max().item())
    print('basis delta',err,flush=True)
    need(err<.0002,'basis')
    del old,z,G,U
    r.log('dev eig',1,42)
    # Only the shared fixed prompt prefix needs regeneration.
    prefix=x[:32].clone()
    for l in range(20):
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),prefix)
        r.log('prefix B'+str(l),l+2,42)
    x[:,:5]=prefix[0,:5]
    val=t.as_tensor(raw(dt,20).copy(),device='cuda')
    mean=mu[r.role[r.valid]];orig=val-mean
    q=t.tensor([[s['a'],s['a'],s['b'],s['b']]for s in r.cc[:330]],device='cuda').flatten()
    m=t.tensor([[s['a'],s['b'],s['a'],s['b']]for s in r.cc[:330]],device='cuda').flatten()
    out=[];energies=[]
    arms=p['design']['ranks']
    for k in arms:
        if k>2560:
            u=V[:,k:];x[r.valid]=val-(orig@u)@u.T
        else:
            u=V[:,:k];x[r.valid]=mean+(orig@u)@u.T
        energies.append(float(((x[r.valid]-val).square().sum()/orig.square().sum()).item()))
        y=t.empty((len(q),r.W,5120),device='cuda')
        for s in range(0,len(q),48):
            a,b0=q[s:s+48],m[s:s+48]
            y[s:s+48]=t.where(r.name[a,:,None],x[b0],x[a])
        out.append(y)
    t.cuda.empty_cache()
    for l in range(20,40):
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            for y in out:r.step(L,y)
        r.log('replay B'+str(l),l+2,42)
    scores=np.stack([cpu(r.scores(y[t.arange(len(q),device='cuda'),r.end[q]+6])).reshape(330,4,11)for y in out])
    prior=np.load(dt/'measure.npz')
    tol=float(abs(scores[0]-prior['cut40'][3]).max())
    print('2048 replay',tol,flush=True)
    need(tol<.0005 and np.isfinite(scores).all(),'prior')
    np.savez(d/'refine.npz',ranks=arms,scores=scores,replay=tol,energy=energies)
    r.log('done',42,42)
def extra(tag):
    guard96();valid96('dev1');valid96('test1')
    p=initial82(tag)
    need(p['snapshot']==ix['snapshot'] and p['choices']==ix['choices'],'snapshot')
    p.update(phase=4596,parent=PRE95,seed=4561)
    p['design']=dict(docs={k:sha(D/k)for k in ('protocol.md','diagnostics.md','result.json','test1/local/index.json','dev1/local/index.json')},ranks=[2048]+choose(),offline=True,precision='FP32')
    for u in ['p4593_base','p4593_gpu','p4595_panel','p4595_gpu','p4595_generate','p4595_score','p4596_field','p4596_generate','p4596_cut','p4596_score','p4596_refine']:
        p['code'][u+'.py']=sha(Path(__file__).with_name(u+'.py'))
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D;b.gpu(p,refine)
def assess(tag):
    d=valid96(tag);r=np.load(d/'refine.npz')
    dr,dt,rr,n,dd,ct,z,p,y=get96()
    g=Family(np.array([rr[n+c['a']]['family'] for c in ct[:330]]))
    res={}
    for k,v in zip(r['ranks'],r['scores']):
        item=scorearm(z['y40'][:330],v,p['mean'][:330],g)
        res[str(k)]=item
        print(k,[item[s]['ci']for s in ['C','M','top']],item['pass'],item['simul'])
    save(D/'refined.json',res)
if __name__=='__main__':
    if sys.argv[1]=='score':assess(sys.argv[-1])
    else:extra(sys.argv[-1])

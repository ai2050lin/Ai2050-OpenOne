"""Complete the missing non-name denominator and terminal trajectory, never change answers."""
from p4499_base import *
ROOT=BASE/'field';D=ROOT/'local';PF=ROOT/'preflight.json'
LAYERS=[0,8,12,15,19,23,26,28,30]
def prior():prior99()
def design():
    plan,q,s=plan99(__file__,'field','补齐名称以外的竞争项并核验花果读取恒等式',
     '末位注意力总量的花果差可经名称和非名称两组键的对数配分差复算。名称侧变化未必能独自解释。找出应当单独干预的项。',
     '沿用 P4488 的完整名称键与查询，缺的非名称键、末位轨迹和真实旋转表一次补齐。只保存两个目标头。',
     'Prior coverage lacks terminal states after part and non-name keys. Qwen3 1360 BF16. '
     'Require exact P4488 post-RoPE Q and every name K,V, equal name arrays across parts. '
     'Check max absolute mass error <1e-5, centered name log-ratio residual <1e-8. '
     'Compute observed part contrast in logit(m) as difference of two log sums, and signed '
     'projection, cancellation and R explained by holding each partition fixed. These are '
     'associations only. Predefined dominant if projection >.50 with lower>.50 AND alone R>.1 '
     'both forms. Report B28/H6 and B30/H5 separately. Store last BF16 inputs hs[0,8,12,15,19,23,26,28,30] '
     'in original order. No part inferred before visible. 4000 fixed family bootstrap seed4475. CUDA 2700s disk192MiB.',
     dict(layers=LAYERS),[],True,True)
    plan['acquisition']['capture'].update(layers=list(range(31)),boundary='Terminal residual checkpoints before B0..30, all post-RoPE K for two heads, full rotation table')
    validate_plan(plan)
    return plan,q,s
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save99(D,q,REF99)
    sel,out,n=masks99(q)
    t,old,log=wide.runner(D);rows=testrows(q)
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        batch=[old.inputs(net,rows[j:j+8]) for j in range(0,N,8)]
        states=[v[0] for v in batch];meta=[v[1:3] for v in batch]
        del batch
        cs=t.stack(net.rope(states[0][:1],t.arange(64,device='cuda')[None]))[:,0]
        np.save(D/'angles.npy',cs.float().cpu().numpy())
        need(t.equal(t.stack([t.cat([r[a][:,-1] for _,r in meta]) for a in [0,1]]),
                     cs[:,t.as_tensor(n-1,device='cuda')]),'angles')
        for l in range(31):
            if l in LAYERS:np.save(D/f'hs{l}.npy',old.bits(t.cat([x[:,-1] for x in states])))
            with net.block(l) as layer:
                K=[];Q=[];V=[]
                for j,(m,r) in enumerate(meta):
                    if l in HEAD:
                        a,k,v=net.qkv(layer,states[j],r);h=HEAD[l]
                        Q.append(a[:,h,-1].clone());K.append(k[:,h].clone());V.append(v[:,h].clone())
                    if l<30:states[j]=old.apply(layer,states[j],m,r)
                if K:
                    z=np.load(rec.D/f'head{l}.npz')
                    need(np.array_equal(old.bits(t.cat(Q)),z['q'][DEV:,0]),'P4488 Q')
                    valid=np.arange(10)<sel.sum(1)[:,None]
                    for key,buff in [('v',V),('k',K)]:
                        x=old.bits(t.cat(buff));ref=z[key][DEV:]
                        need(np.array_equal(x[sel],ref[valid]) and np.array_equal(ref,ref[np.arange(N)^4]),key)
                    x[~(sel|out)]=0
                    np.save(D/f'keys{l}.npy',x)
            log('B'+str(l),l+1,31)
def terms(q,l):
    sel,out,n=masks99(q);ref=np.load(rec.D/f'head{l}.npz')
    Q=f64(ref['q'][DEV:,0]);K=f64(np.load(D/f'keys{l}.npy'))
    score=np.einsum('nd,ntd->nt',Q,K)/128**.5
    def lse(which):return logsumexp(np.where(which,score,-np.inf),axis=1)
    a,b=lse(sel),lse(out)
    mass=ref['mass'][DEV:,0].astype(float)
    err=float(np.abs(expit(a-b)-mass).max())
    need(err<1.e-5 and mass.min()>0 and mass.max()<1,'mass')
    w,_,_,_,_,_,_=packet(l,q)
    y=w[DEV:,0];s=np.arange(10)<sel.sum(1)[:,None]
    k=f64(ref['k'][DEV:])
    h=np.einsum('nd,njd->nj',Q-Q[np.arange(N)^4],k)/128**.5
    diff=np.log(np.where(s,y,1))-np.log(np.where(s,y[np.arange(N)^4],1))-h
    err2=float(np.max(np.abs((diff-(diff*s).sum(1,keepdims=True)/s.sum(1,keepdims=True))*s)))
    need(err2<1.e-8,'centered score')
    return Q,K,a,b,mass,err,err2
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    sel,out,n=masks99(q);f=fam(q);z={};tab=[];summary=[]
    for l in LAYERS:
        x=f64(np.load(D/f'hs{l}.npy'))
        need(x.shape==(N,5120) and np.isfinite(x).all(),'state')
    for l in HEAD:
        Q,K,a,b,m,err,err2=terms(q,l)
        root=z[str(l)]=dict(massError=err,centerError=err2)
        for i,r in enumerate(testrows(q)):
            tab.append(dict(case=r['case_id'],head=l,name=float(a[i]),outside=float(b[i]),mass=float(m[i]),n=int(n[i])))
        for j,fr in enumerate(FRAMES):
            x,y=[minus(one99(t,j)).reshape(85,4) for t in (a,-b)]
            t=x+y;target=(t*t).sum(1)
            group=root[fr]={}
            for key,p in [('name',x),('outside',y)]:
                fit=stats99(q,t,p)['R']
                proj=ratio((t*p).sum(1),target,f)
                energy=ratio((p*p).sum(1),target,f)
                group[key]=dict(R=fit,proj=proj,energy=energy,dominant=bool(proj[1]>.5 and fit[0]>.1))
                summary.append(dict(head=l,frame=fr,term=key,R=fit[0],projection=proj[0],low=proj[1],high=proj[2],energy=energy[0]))
            group['cross']=ratio(2*(x*y).sum(1),target,f)
    return z,tab,summary
if __name__=='__main__':wide.launch(ROOT,design,run,score,prior,True)

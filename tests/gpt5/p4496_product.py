"""Approximate conditional gate corrections and predict the P4495 projection interventions."""
from p4496_base import *
from p4496_field import norm
import p4496_record as stage,p4496_finite2 as ft
from unittest.mock import patch
ROOT=BASE/'product';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='082c9d0e620eeb6130239735076090656d62516b817f310ad2073d820aa6be5a'
CUT=[k for k in pp.CUT if k not in ['all','spin']]
KLIST=[128,1024,4096]
KEYS=['joint','linGate','mix','curve','quadratic','exactCross','exactCurve']+[k+str(n) for k in ('second','first','fixed') for n in KLIST]+CUT
idx=KEYS.index
ARMS=[ft.arm(k,'RAM') for k in KEYS]
def prior():ft.prior();checkmod(ft,PAR)
def design():
    return plan96(__file__,'product','用局部门乘积预报非线性与真实固定分支的后果',
       '在精确处理残差归一化和注意力后，门的二阶局部项可预报物名的非线性传入和原模型固定分支的相互作用。',
       '不使用干预后实测值。从自然门、上投影和预报增量计算二阶修正，等量比较逐词片选单元、线性响应与固定随机列。',
       'Large P4495 subtraction. Real clamp outcomes used for scoring only. Clean BF16 re-anchored FP32. '
       'RMS and attention finite, SiLU(g)*u expansion to total order two, plus mix-only, curvature-only, '
       'full cross or full curvature alone. Separate: use top 128/1024/4096 by absolute second order to '
       'replace linear MLP increments at those cells by exact values. Equal budget top linear or fixed random '
       'seed4496. All use dense first order. Log top1024 frequency per layer and frame. Primary quadratic '
       'vs gate-linear R>.5 gain>=.10 lower>0 for V and native ten score single and crossed both frames. '
       'Sparse requires R>.5 gain>=.05 lower>0 over both comparators per budget. Interventions B6..29 '
       'frozen QK, V, gate, up, QKV, gate+up, all or time splits at13/20. Predict clamp minus full, '
       'and five four-cell interactions from same quadratic approximation. Require R>.30 gain>=.05 lower>0 '
       'vs zero and channel-roll per frame and contrast. Reproduce independent joint and linGate estimates '
       'relative <.001. Quarantine entire numerical failures. Same exposed forms family4000 seed4475. '
       'CUDA 2700s 72MiB.',
       dict(parent_finite=PAR,arms=ARMS,budgets=KLIST),['p4496_energy.py','p4496_field.py','p4496_record.py','p4496_finite.py','p4496_finite2.py'],True)
def operands(t,net,layer,x,dx,angles,pre,flags):
    b0,n,r,d=dx.shape
    a=layer.self_attn
    u,du=norm(t,layer.input_layernorm,x[:,:,None],dx,flags['R'])
    def pair(mod,ln=None):
        def proj(v):return mod(v).reshape(b0*n,v.shape[2],-1,128).transpose(1,2)
        y,z=proj(u),proj(du)
        if ln is not None:y,z=norm(t,ln,y,z,flags['A'])
        return y,z
    q,dq=pair(a.q_proj,a.q_norm);k,dk=pair(a.k_proj,a.k_norm);v,dv=pair(a.v_proj)
    rot=[z.flatten(0,1)[:,None] for z in angles]
    q,k=net.rotate(q,k,*rot);dq,dk=net.rotate(dq,dk,*rot)
    def arrange(z):
        if z.shape[1]!=40:z=z.repeat_interleave(net.G,1)
        return z.reshape(b0,n,40,-1,128).permute(0,2,3,1,4)
    q,k,v,dq,dk,dv=map(arrange,(q,k,v,dq,dk,dv))
    kk,vv=[t.cat([z.expand(b0,-1,-1,-1)[:,:,None],u],3) for z,u in zip(pre,(k,v))]
    mask=t.ones(n,kk.shape[3],device='cuda',dtype=t.bool).tril(kk.shape[3]-n)
    useA=flags['A'][...,None]
    dq=dq*flags['q'][...,None]
    dk=dk*flags['k'][...,None]
    dv=dv*flags['v'][...,None]
    s=q@kk.transpose(-2,-1)
    ds=dq@kk.transpose(-2,-1)
    ds[..., -n:]+=(q+useA* dq)@dk.transpose(-2,-1)
    def prob(z):return (z*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
    w=prob(s)
    dw=t.where(useA,prob(s+ds)-w,(ds-(ds*w).sum(-1,keepdim=True))*w*a.scaling)
    base=w@vv
    delta=dw@vv+(w+useA*dw)[..., -n:]@dv
    def join(z):return z.permute(0,3,2,1,4).reshape(b0,n,-1,5120)
    y=x[:,:,None]+a.o_proj(join(base))
    dy=dx+a.o_proj(join(delta))
    return y,dy,mask
def advance(t,net,l,layer,x,dx,angles,pre,flags,check,gate,meta):
    if l not in meta['allow']:
        fixed=[pp.tags(key,l) if key in CUT else '' for key in KEYS]
        meta['allow'][l]={k:t.tensor([k not in v for v in fixed],device='cuda')[None,None,:,None] for k in 'qkvgu'}
    flags=flags.copy()
    for k in 'qkvgu':
        flags[k]=meta['allow'][l][k]
    y,dy,mask=operands(t,net,layer,x,dx,angles,pre,flags)
    h,dh=norm(t,layer.post_attention_layernorm,y,dy,flags['R'])
    m=layer.mlp
    g,u=m.gate_proj(h),m.up_proj(h)
    dg,du=m.gate_proj(dh),m.up_proj(dh)
    dz=gate(t,l,layer,g,u,dg*flags['g'],du*flags['u'],flags,meta)
    z=dy+m.down_proj(dz)
    if check is not None:
        def ref(xs):
            q,k,v=net.qkv(layer,xs,angles)
            def add(p,x0):return t.cat([p.expand(len(xs),-1,-1,-1),x0],2)
            w=((q@add(pre[0],k).transpose(-2,-1))*layer.self_attn.scaling).masked_fill(~mask,-t.inf).softmax(-1)
            v0=xs+layer.self_attn.o_proj((w@add(pre[1],v)).transpose(1,2).flatten(2))
            return v0+m(layer.post_attention_layernorm(v0))
        full=ref(x+dx[:,:,check])-ref(x)
        err=float((z[:,:,check]-full).norm()/full.norm().clamp_min(1e-10))
    else:err=None
    return z,err
def gate0(t,l,layer,g,u,dg,du,flags,meta):
    # dg,du are preactivation increments, not unembedding directions.
    s=g.sigmoid();h=g*s
    grad=s*(1+g*(1-s))
    half=.5*s*(1-s)*(2+g*(1-2*s))
    linear=grad*u*dg+h*du
    mix=grad*dg*du
    curve=half*u*dg.square()
    second=mix+curve
    out=linear+second
    def exact(i):
        return layer.mlp.act_fn(g[:,:,0]+dg[:,:,i])*(u[:,:,0]+du[:,:,i])-h[:,:,0]*u[:,:,0]
    out[:,:,0]=exact(0)
    out[:,:,1]=linear[:,:,1]
    out[:,:,2]=linear[:,:,2]+mix[:,:,2]
    out[:,:,3]=linear[:,:,3]+curve[:,:,3]
    for name in ['exactCross','exactCurve']:
        i=idx(name);ds0=layer.mlp.act_fn(g[:,:,0]+dg[:,:,i])-h[:,:,0]
        other=ds0*du[:,:,i] if name=='exactCross' else (ds0-grad[:,:,0]*dg[:,:,i])*u[:,:,0]
        out[:,:,i]=linear[:,:,i]+other
    if l not in meta['freq']:
        width=g.shape[-1]
        meta['freq'][l]=t.zeros((2,width),device='cuda',dtype=t.int32)
        meta['fixed'][l]=t.tensor(np.random.default_rng(4496+l).permutation(width)[:max(KLIST)],device='cuda')
        meta['cursor'][l]=0
    frame,valid=meta['groups'][meta['cursor'][l]]
    meta['cursor'][l]+=1
    for select in ('second','first','fixed'):
        for k in KLIST:
            i=idx(select+str(k))
            if select=='fixed':
                ids=meta['fixed'][l][:k][None,None].expand(*g.shape[:2],-1)
            else:
                raw=second if select=='second' else linear
                ids=raw[:,:,i].abs().topk(k,dim=-1,sorted=False).indices
            if select=='second' and k==1024:
                extra=t.as_tensor(valid,device='cuda',dtype=t.int32)[:,:,None].expand_as(ids)
                meta['freq'][l][frame].scatter_add_(0,ids.flatten(),extra.reshape(-1))
            def get(x):return x.gather(2,ids)
            v=layer.mlp.act_fn(get(g[:,:,0])+get(dg[:,:,i]))*(get(u[:,:,0])+get(du[:,:,i]))-get(h[:,:,0])*get(u[:,:,0])
            out[:,:,i]=linear[:,:,i].scatter(2,ids,v)
    return out
@threadpool_limits.wrap(limits=3)
def run(q,s):
    _,sizes,_=panel(q)
    groups=[]
    for start in (0,340):
        order=np.argsort(sizes[start:start+340],kind='stable')+start
        for j in range(0,340,12):
            n=sizes[order[j:j+12]]
            groups.append((start//340,np.arange(n.max())[None,:]<n[:,None]))
    meta=dict(groups=groups,allow={},cursor={},freq={},fixed={})
    with patch.object(stage,'advance',advance):
        stage.collect(D,q,ARMS,gate0,meta)
    need(all(v==len(groups) for v in meta['cursor'].values()),'batch counts')
    a=np.stack([meta['freq'][l].cpu().numpy() for l in range(6,30)])
    need(np.all(a.sum(-1)==sizes.reshape(2,-1).sum(1)*1024),'frequency')
    np.save(D/'count.npy',a)
def evalpairs(y,est,c,f):
    zero=measure(y,est,np.zeros_like(y),f)
    extra=measure(y,est,c,f)
    for fr in FRAMES:
        for key,r in zero[fr].items():
            r['alt']=extra[fr][key]
            r['win']=bool(r['passed'] and r['R'][0]>.30 and r['alt']['passed'])
    return zero
def addrow(out,arm,mode,stats):
    for fr in FRAMES:
        for k,r in stats[fr].items():
            out.append(dict(arm=arm,mode=mode,frame=fr,metric=k,R=r['R'][0],low=r['R'][1],high=r['R'][2],
              simple=r['alt']['simple'][0],gain=r['alt']['gain'][0],gainLow=r['alt']['gain'][1],win=r['win']))
def sufficient(r,goal=.50,gain=.05):
    return all(w['R'][0]>goal and w['gain'][0]>=gain and w['gain'][1]>0 for v in r.values() for w in v.values())
def feature_table(q,first):
    a=np.load(D/'count.npy')
    sizes=panel(q)[1].reshape(2,-1).sum(1)
    need(np.all(a.sum(-1)==sizes*1024),'real tokens')
    out=[]
    for i,(u,v) in enumerate(a):
        ia=np.argsort(-u,kind='stable')[:128];ib=np.argsort(-v,kind='stable')[:128]
        out.append(dict(block=i+6,width=a.shape[-1],unit=int(ia[0]),card=float(u[ia[0]]/sizes[0]),
               profile=float(v[ia[0]]/sizes[1]),shared=len(set(ia)&set(ib)),peakProfile=int(ib[0])))
    src.write_csv(D/'units.csv',out)
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,4)
    q0=read(D/'source.json');bad=q0['invalid']
    need(not set(bad)&{'joint','linGate'},'controls')
    x=np.load(D/'estimate.npy').astype(float)
    v0=np.load(ft.D/'estimate.npy').astype(float)
    err=[rel(x[:,i],v0[:,ft.idx(k)]) for i,k in enumerate(['joint','RA'])]
    need(max(err)<.001,'replication '+str(err))
    _,truth,delta=pp.observations()
    J=ft.fixedJ();f=fam(q);out=[];tab=[];rows=crosscheck(q)
    result=dict(invalid=bad,replication=err,units=feature_table(q,first))
    for j,(mode,y) in enumerate([('V',truth),('native',delta)]):
        ux=lambda v:v if mode=='V' else J(v)
        z=result[mode]={}
        for key in KEYS:
            if key in bad or key in CUT:continue
            v=ux(x[:,idx(key)])
            compare=ux(x[:,idx('linGate')])
            a=z[key]=evalpairs(y[:,0],v,compare,f)
            addrow(out,key,mode,a)
        bud=result['sparse'+mode]={}
        for k in KLIST:
            focus='second'+str(k)
            if any(p+str(k) in bad for p in ('second','first','fixed')):continue
            r=bud[str(k)]={}
            for p in ['first','fixed']:
                r[p]=measure(y[:,0],ux(x[:,idx(focus)]),ux(x[:,idx(p+str(k))]),f)
            r['success']=all(sufficient(r[p]) for p in ['first','fixed'])
        if 'quadratic' not in bad:
            def change(key):return x[:,idx(key)]-x[:,idx('quadratic')]
            for k in CUT:
                if k in bad:continue
                actual=y[:,pp.BR.index(k)]-y[:,0]
                pred=ux(change(k))
                a=z[k]=evalpairs(actual,pred,np.roll(pred,1,-1),f)
                addrow(out,k,mode,a)
            for k,keys in fc.CELLS.items():
                if set(keys)&set(bad):continue
                pred=ux(change(keys[2])-change(keys[0])-change(keys[1]))
                actual=fc.interact(y,k)[1]
                a=z['I_'+k]=evalpairs(actual,pred,np.roll(pred,1,-1),f)
                addrow(out,'I_'+k,mode,a)
        log('contrast',j+1,4)
    for i,row in enumerate(rows):
        tab.append(dict(case=row['case_id'],**{k:float(np.linalg.norm(x[i,idx(k)]-truth[i,0]))
                                  for k in KEYS if k not in bad and k not in CUT}))
    log('complete',4,4)
    return result,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)

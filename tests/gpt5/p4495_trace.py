"""Name-position Jacobian with clean exogenous MLP events only. No use of measured target changes to fit."""
from p4495_base import *
from contextlib import ExitStack
ROOT=BASE/'trace';D=ROOT/'local';PF=ROOT/'preflight.json'
VARS=['all','noW','noV','noGate','noUp','noMLP','noAtt','spin']
ARMS=['large5','large20','odd5','odd20']+VARS[1:]+['direct5','direct20','sum5','sum20']
idx=ARMS.index
def prior():prior95()
def design():
    return plan95(__file__,'trace','物名写入经原生层导数能否预报两头的内容及颜色',
       '在物名结束前逐层传播天然 MLP 写入的改变，比直接相加更能预报两头 V 及颜色的个体差。',
       '在原始自然 BF16 前缀上分支，FP32 传播注意力权重与值、门和上投影的一阶响应。真值仅供评分。',
       'Qwen3-14B, old paired families. Natural MLP dose only at name span. 50% subtraction of '
       'centred write or symmetric 2% residual scale. Prefix dedup exact, V parity required. '
       'FP32 local analytic derivative vs autograd JVP at first batch B6..29 relative <.001 each. '
       'Forward block RMS relative <.02. Nominal V256 and centered ten-color change via frozen '
       'P4494 J, each scored alone and species by part double difference. Primary large B5..12. '
       'Require R>.10 gain>=.05 lower>0 vs historical direct (renorm) and rolled clean input '
       'for both panels. Removal diagnostics only for large B5..12. Late B20..27 and small compare '
       'to direct and no prediction, report native and tail32 separately. No inference from failed '
       'resolution. 4000 family draws seed4475. 72 MiB CUDA 2700s.',
       dict(arms=ARMS,head=[list(v) for v in HEAD.items()],windows=[list(v) for v in upstream.WINDOWS]),[],True)
def broadcast(t,a,x,dx,net,layer,angles,pre,check):
    # x=B,T,D; dx=B,T,A,D. Cross-name-position paths are causal within one row.
    b0,n,r,d=dx.shape
    q,k,v,dq,dk,dv=tr.qkv(t,net,layer,x.flatten(0,1)[:,None],dx.flatten(0,1),
                            tuple(c.flatten(0,1)[:,None] for c in angles))
    def arrange(z):return z.reshape(b0,n,40,-1,128).permute(0,2,3,1,4)
    q,k,v,dq,dk,dv=map(arrange,(q,k,v,dq,dk,dv))
    kk,vv=[t.cat([z.expand(b0,-1,-1,-1)[:,:,None],u],3) for z,u in zip(pre,(k,v))]
    mask=t.ones(n,kk.shape[3],device='cuda',dtype=t.bool).tril(kk.shape[3]-n)
    w=((q@kk.transpose(-2,-1))*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
    dp=dq@kk.transpose(-2,-1)
    dp[..., -n:]+=q@dk.transpose(-2,-1)
    dw=(dp-(dp*w).sum(-1,keepdim=True))*w*a.scaling
    outW=dw@vv;outV=w[..., -n:]@dv
    outW[:,:,[idx('noW'),idx('noAtt')]]=0
    outV[:,:,[idx('noV'),idx('noAtt')]]=0
    def join(z):return z.permute(0,3,2,1,4).reshape(b0,n,-1,5120)
    y=x[:,:,None]+a.o_proj(join(w@vv))
    dy=dx+a.o_proj(join(outW+outV))
    ml=layer.mlp
    u,du=tr.norm(t,layer.post_attention_layernorm,y,dy)
    g=ml.gate_proj(u);up=ml.up_proj(u);s=g.sigmoid()
    dg=s*(1+g*(1-s))*up*ml.gate_proj(du)
    dg[:,:,[idx('noGate'),idx('noMLP')]]=0
    da=g*s*ml.up_proj(du);da[:,:,[idx('noUp'),idx('noMLP')]]=0
    z=y+ml.down_proj(g*s*up)
    dz=dy+ml.down_proj(dg+da)
    if check:
        def ref(xs):
            query,key,value=net.qkv(layer,xs,angles)
            join0=lambda p,x0:t.cat([p.expand(b0,-1,-1,-1),x0],2)
            logits=query@join0(pre[0],key).transpose(-2,-1)
            prob=(logits*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
            v0=xs+a.o_proj((prob@join0(pre[1],value)).transpose(1,2).flatten(2))
            return v0+ml(layer.post_attention_layernorm(v0))
        _,j0=t.autograd.functional.jvp(ref,x,dx[:,:,0])
        err=float((j0-dz[:,:,0]).norm()/j0.norm().clamp_min(1e-12))
    else:err=None
    return z[:,:,0],dz,err
def setup(t,old,net,q):
    rows=q['cases'];states=[];meta=[]
    for i in range(0,TOTAL,8):
        x,m,r,_=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((m,r))
    keep,ix,si,pos,n,h=split0(t,q)
    lab=t.tensor(paths.role(rows),device='cuda')
    prefix=[tuple(rows[k]['ids'][:j]) for k,j in zip(keep[DEV//2:],h[DEV//2:])]
    need(all(len(set(chunk))==1 for chunk in [prefix[:340],prefix[340:]]) and len(prefix)==680,'frame prefixes')
    row=t.tensor(keep[DEV//2:],device='cuda')
    count=t.tensor(n[DEV//2:],device='cuda')[:,None]
    j=t.arange(10,device='cuda')[None]
    valid=j<count
    col=t.tensor([64-len(rows[k]['ids'])+min(rows[k]['spans']['N']) for k in keep[DEV//2:]],device='cuda')[:,None]+t.minimum(j,count-1)
    need(t.all(lab[row[:,None],col]==2).item(),'name')
    devpos=t.where((lab[:DEV]==2)&(t.arange(DEV,device='cuda')[:,None]%8<4))
    mat=t.tensor(upstream.binmap(q),device='cuda')
    angles=tuple(t.cat([x[1][i] for x in meta])[row[:,None],col].float() for i in range(2))
    return states,meta,row,col,valid,(count-1)*10+j,angles,mat,devpos,h[DEV//2:]
def clean(t,old,layer,states,meta,active):
    mids=[];pre=[]
    def get(_,args,out):mids.append(out)
    def before(_,args):pre.append(args[0])
    with ExitStack() as stack:
        if active:
            stack.enter_context(layer.mlp.register_forward_hook(get))
            stack.enter_context(layer.post_attention_layernorm.register_forward_pre_hook(before))
        for j,(mask,rot) in enumerate(meta):
            states[j]=old.apply(layer,states[j],mask,rot)
    return mids,pre
def value0(t,net,layer,l,x,dx,q,row,valid):
    ln=layer.input_layernorm
    a=layer.self_attn;h=HEAD[l]//net.G
    sl=slice(128*h,128*h+128)
    base=t.tensor(packet(l,q)[2],device='cuda',dtype=t.float32)[row]
    val=a.v_proj(ln(x))[...,sl].float()
    need(t.equal(val[valid],base[valid]),'V reference')
    w=a.v_proj.weight[sl].float()
    _,dv=tr.norm(t,ln,x.float()[:,:,None],dx)
    return merge(t,q,l,(dv@w.T)*valid[:,:,None,None])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    t,old,log=runner(D);rows=q['cases']
    with t.no_grad():
        net=old.Stream(q['snapshot'])
        states,meta,row,col,valid,bins,angles,mat,devpos,h=setup(t,old,net,q)
        def take(xs):return t.cat(xs)[row[:,None],col]
        dx=t.zeros((680,10,len(ARMS),5120),device='cuda')
        errs=[];changes=[];curve=[]
        for l in range(31):
            with net.block(l) as layer:
                layer.requires_grad_(False)
                if l<5:
                    clean(t,old,layer,states,meta,False)
                    if l==4:log('prefix',5,31)
                    continue
                x=take(states)
                if l in HEAD:changes.append(value0(t,net,layer,l,x,dx,q,row,valid))
                if l==30:break
                pref=[]
                for start in [0,340]:
                    r=int(row[start]);u=int(col[start,0]);r0=r%8
                    _,k,v=net.qkv(layer,states[r//8],meta[r//8][1])
                    pref.append(tuple(z[r0:r0+1,:,u-int(h[start]):u].float() for z in (k,v)))
                active=next((i for i,(a,b0) in enumerate(upstream.WINDOWS) if a<=l<b0),None)
                mids,pre=clean(t,old,layer,states,meta,active is not None)
                if active is not None:
                    mu=mat@t.cat(mids[:DEV//8])[devpos].float()
                    sub=take(mids).float()-mu[bins.clamp_max(99)]
                    small=.02*sub*(take(pre).float().norm(dim=-1,keepdim=True)/sub.norm(dim=-1,keepdim=True).clamp_min(1e-12))
                    del mu
                del mids,pre
                target=take(states).float()
                layer.float()
                check=[];err=None
                if l>5:
                    for i in (0,1):
                        end=(i+1)*340
                        for j in range(i*340,end,20):
                            sl=slice(j,j+20)
                            u,v,err0=broadcast(t,layer.self_attn,x[sl].float(),dx[sl,:,:idx('direct5')],net,layer,
                                   tuple(z[sl] for z in angles),pref[i],j==0)
                            if j==0:err=err0
                            check.append(u)
                            dx[sl,:,:idx('direct5')]=v
                    err1=float((t.cat(check)[valid]-target[valid]).norm()/target[valid].norm())
                    need(err<.001 and err1<.02,'derivative '+str([l,err,err1]))
                    errs.append([l,err,err1])
                if active is not None:
                    large=-.5*sub
                    for j in [active,idx('direct5')+active]:dx[:,:,j]+=large
                    for j in [2+active,idx('sum5')+active]:dx[:,:,j]+=small
                    if active==0:
                        dx[:,:,4:idx('spin')]+=large[:,:,None]
                        dx[:,:,idx('spin')]+=large.roll(1,-1)
                    del small,large,sub
                dx*=valid[:,:,None,None]
                curve.append(dx.norm(dim=3).square().sum(1).cpu().numpy())
                log('name'+str(l),l+1,31)
        out=np.concatenate(changes,-1)
        need(np.isfinite(out).all(),'finite')
        np.save(D/'trace.npy',out)
        np.save(D/'energy.npy',np.stack(curve))
        save(D/'source.json',dict(grid=digest(q),errors=errs,arms=ARMS))
        log('V',31,31)
def reference(tag,l):
    mod=upstream if tag=='large' else sym
    live,nom,_=route.changes(mod)
    key='norm' if tag=='large' else 'direct'
    take=lambda arm:route.pick(nom,mod,arm,l)
    return take('live'),take(key),take('wrong')
def tasks():
    for tag,mod,scores in route.readouts():
        for l in (5,20):
            y,d,r=reference(tag,l)
            yield tag+str(l),'V',y,d,r
            for mode,z in scores:
                truth=route.pick(ten(center(z)),mod,'live',l,True)
                yield tag+str(l),mode,truth,deriv(d),deriv(r)
def rowscores(out,frame,key,mode,label,a,yy,f,fx,d,r):
    first=fx['all'];result=armscore(yy,first,d,r,f)
    result['ablate']={k:fitstat(yy,first,v,f) for k,v in fx.items()}
    out.append(dict(frame=frame,key=key,mode=mode,metric=label,**{
        k:result['ablate'][k]['simple'][0] if k in fx else '' for k in VARS+['directSlope']},
        direct=result['simple'][0],wrong=result['roll']['simple'][0],joint=result['joint']))
    return result
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    tab=[];out=[];f=fam(q);rows=crosscheck(q)
    x=np.load(D/'trace.npy').astype(float)
    need(x.shape==(N,len(ARMS),256),'capture')
    errs=np.array(read(D/'source.json')['errors'])
    r=dict(jvp=float(errs[:,1].max()),replay=float(errs[:,2].max()))
    for m,(key,mode,y,d,rot) in enumerate(tasks()):
        pr=r.setdefault(key,{}).setdefault(mode,{})
        entries={'all':x[:,idx(key)]}
        if key=='large5':entries.update({v:x[:,idx(v)] for v in VARS[1:]})
        entries['directSlope']=x[:,idx(('direct' if key.startswith('large') else 'sum')+key.lstrip('largeod'))]
        if mode!='V':entries={k:deriv(v) for k,v in entries.items()}
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i);ch=pr[frame]={}
            for label,fn in [('single',lambda z:z),('interaction',cross)]:
                fx={k:fn(z[sl]) for k,z in entries.items()}
                rot0=entries.get('spin',np.zeros_like(y))
                ch[label]=rowscores(out,frame,key,mode,label,i,fn(y[sl]),f,fx,fn(d[sl]),fn(rot0[sl]))
        for i,row in enumerate(rows):
            tab.append(dict(case=row['case_id'],key=key,mode=mode,
                  error=float(np.linalg.norm(y[i]-entries['all'][i])),direct=float(np.linalg.norm(y[i]-d[i]))))
        log('score',m+1,10)
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)

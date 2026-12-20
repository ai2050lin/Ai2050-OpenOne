"""Local forward derivatives. No weight modification or activation patch in this run."""
import time
from p4465_predict import (np,D,j,r,u,UNIT,ARMS,METHODS,SCALES,parent,save,need,file_sha,runtime_identity,check_write,f64,read)
def startup(q,d,seconds):
    import torch as t,psutil
    import p4440_order as old
    old.t=t
    t.manual_seed(4440)
    t.set_float32_matmul_precision('highest')
    proc=psutil.Process()
    start=time.monotonic()
    def log(step,i,n):
        sec=time.monotonic()-start
        msg=(f'{parent.now()} {step} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} peak_host_MiB={proc.memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        if sec>=seconds:raise TimeoutError('budget')
        check_write(d,2*2**30)
        need(min(parent.ram())>=2*2**30 and t.cuda.mem_get_info()[0]>1.5*2**30,'guard')
    need(t.cuda.is_available() and t.cuda.is_bf16_supported() and min(parent.ram())>=9*2**30 and
         t.cuda.mem_get_info()[0]>=12*2**30,'initial resources')
    old.log=log
    log('start',0,1)
    save(d/'runtime.json',dict(machine=t.cuda.get_device_name(),runtime=runtime_identity(),plan=file_sha(d.parent/'plan.json'),
         receipt=file_sha(d.parent/'preflight.json'),snapshot=q['snapshot'],seed=4440))
    return old,old.Stream(q['snapshot']),log
def array(d,name,n=2048):
    return np.lib.format.open_memmap(d/(name+'.npy'),mode='w+',dtype=np.uint16,shape=(n,64,5120))
def full34(s,ix):
    oldrows=np.load(j.D/'hs34.npy',mmap_mode='r')
    extra=np.load(D/'missing34.npy',mmap_mode='r')
    lookup={k:v for k,v in zip(s['have'],s['original'],strict=True)}
    inv={k:v for v,k in enumerate(s['missing'])}
    return np.stack([oldrows[lookup[i]] if i in lookup else extra[inv[i]] for i in ix])
def snapshot(rows,net,old,log,s):
    import torch as t
    gaps=s['missing']
    inp=[old.inputs(net,[rows[k] for k in gaps[i:i+8]]) for i in range(0,len(gaps),8)]
    hs=[v[0] for v in inp]
    meta=[v[1:] for v in inp]
    del inp
    ar=t.arange(8,device='cuda')[:,None]
    for l in range(34):
        with net.block(l) as layer:
            hs=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(hs,meta,strict=True)]
        if l%4==3 or l==33:
            vals=t.cat([x[ar,pos] for x,(_,_,pos) in zip(hs,meta,strict=True)])
            exp=np.concatenate([np.load(r.D/f'{g}_hs{l+1:02d}.npy',mmap_mode='r') for g in ['pilot','main']])
            need(np.array_equal(old.bits(vals),exp[gaps]),'B'+str(l))
            log('fill_prefix',l+1,145)
    dest=array(D,'missing34',len(gaps))
    for i,v in enumerate(hs):dest[i*8:i*8+8]=old.bits(v)
    dest.flush()
def capture(rows,net,old,log,s):
    import torch as t
    B=array(D,'natural35')
    products=[]
    with net.block(34) as layer:
        col=layer.mlp.down_proj.weight[:,UNIT].float().clone()
        def take(_,args):products.append(args[0][:,:,UNIT].clone())
        with layer.mlp.down_proj.register_forward_pre_hook(take):
            for n in range(0,2048,256):
                hs=t.from_numpy(full34(s,range(n,n+256))).view(t.bfloat16).cuda()
                for j0,x in enumerate(hs.split(8)):
                    off=n+8*j0
                    _,mask,rot,_=old.inputs(net,rows[off:off+8])
                    B[off:off+8]=old.bits(old.apply(layer,x,mask,rot))
        B.flush()
    z=t.cat(products)
    need(np.array_equal(B[:,-1],u.state(35)[:,1]) and
         np.array_equal(old.bits(z[:,-1]),u.source('B34','product')[:,UNIT]),'B34')
    np.savez(D/'origin.npz',z=old.bits(z),column=col.cpu().numpy())
    log('base35',35,145)
    return B,z.float(),col
def shadow(net,layer,x,mask,rot):
    # Valid rows attend to precisely their nonpadding causal prefix.
    q,k,v=net.qkv(layer,x,rot)
    att=((q@k.transpose(2,3))*layer.self_attn.scaling).masked_fill(~mask,-1e20).softmax(-1)
    prod=(att@v).transpose(1,2).reshape(x.shape)
    y=x+layer.self_attn.o_proj(prod)
    return y+layer.mlp(layer.post_attention_layernorm(y))
def advance(net,old,log,rows,B,z,col):
    import torch as t
    checks=[];states={}
    for n in range(0,2048,512):
        xs=list(t.from_numpy(np.array(B[n:n+512])).view(t.bfloat16).cuda().split(8))
        meta=[old.inputs(net,rows[k:k+8])[1:] for k in range(n,n+512,8)]
        allp=z[n:n+512,:,None]*col
        last=t.zeros_like(allp)
        last[:,-1]=col
        seeds=[list(allp.split(8)),list(last.split(8))]
        del allp,last
        for l in range(35,40):
            with net.block(l) as layer:
                clean=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(xs,meta,strict=True)]
                need(np.array_equal(old.bits(t.cat([x[:,-1] for x in clean])),u.state(l+1)[n:n+512,1]),'natural'+str(l))
                layer.requires_grad_(False).float()
                drift=[];denom=[];inner=[]
                for b,(x,(mask,rot,_)) in enumerate(zip(xs,meta,strict=True)):
                    rot=tuple(a0.float() for a0 in rot)
                    fn=lambda h:shadow(net,layer,h,mask,rot)
                    primal=x.float()
                    if b==0:
                        with t.enable_grad():
                            h=primal.detach().requires_grad_()
                            y=fn(h)
                            w=t.randn_like(y[:,-1])
                            rev=t.autograd.grad((y[:,-1]*w).sum(),h)[0]
                        del h,y
                    for table in seeds:
                        dx=table[b]
                        f,df=t.func.jvp(fn,(primal,),(dx,))
                        if b==0:
                            lhs=(df[:,-1]*w).sum(-1)
                            rhs=(rev*dx).sum((1,2))
                            inner.append(float((lhs-rhs).norm()/lhs.norm().clamp_min(1e-8)))
                        table[b]=df
                    orig=clean[b][:,-1].float()
                    drift.append((f[:,-1]-orig).square().sum())
                    denom.append(orig.square().sum())
                    if b==31:log('jvp_half_'+str(n)+'_'+str(l),35+20*(n//512)+4*(l-35)+2,145)
                err=float((sum(drift)/sum(denom)).sqrt())
                checks.append(dict(offset=n,layer=l,rel=err,adjoint=inner))
                need(max(inner)<=.002 and err<=.05,'derivative '+str(checks[-1]))
            xs=clean
            for key,data in zip(['all','end'],seeds,strict=True):
                states.setdefault(key+str(l),[]).append(t.cat([v[:,-1] for v in data]).cpu().numpy())
            log('jvp_'+str(n)+'_'+str(l),35+20*(n//512)+4*(l-34),145)
        del xs,seeds,clean,table,meta
    vals={k:np.concatenate(v) for k,v in states.items()}
    need(all(np.isfinite(v).all() for v in vals.values()),'derivatives')
    np.savez(D/'sensitivity.npz',**vals)
    save(D/'diagnostics.json',checks)
    return vals
def last_jvp(h,v,weight,eps):
    inv=(h.square().mean(-1,keepdim=True)+eps).rsqrt()
    return (v-h*(h*v).mean(-1,keepdim=True)*inv.square())*inv*weight
def prediction(q,net,old,log,z,col,states):
    import torch as t
    from p4465_rank import package
    ids=sum(q['design']['choices'],[])
    ns=net.net.model.norm
    W=net.net.lm_head.weight.float()
    h=t.from_numpy(u.state(40)[:,1].copy()).view(t.bfloat16).cuda()
    def derivative(v):return last_jvp(h.float(),v,ns.weight.float(),ns.variance_epsilon)
    last=z[:,-1,None]
    full=derivative(t.from_numpy(states['all39']).cuda())
    end=derivative(t.from_numpy(states['end39']).cuda())
    direct=derivative(col)
    flat=full[:256].mean(0)
    beta=(last[:256]*full[:256]).sum(0)/last[:256].square().sum()
    slopes=dict(flat=flat.expand_as(full),scalar=last*beta,direct=last*direct,last=last*end,full=full)
    rawlog=[np.load(r.D/f'{k}_logits.npy',mmap_mode='r') for k in ['pilot','main']]
    output={}
    archived=read(j.D/'selection.json')
    idx=np.array(archived['indices'])
    z0=z[:,-1].cpu().numpy()[idx]
    delta=z0[np.arange(len(idx))^1]-z0
    for n in range(0,len(h),64):
        b=slice(n,n+64)
        base=net.logits(h[b])
        ref=rawlog[0][b] if n<256 else rawlog[1][n-256:n-192]
        need(np.array_equal(old.bits(base),ref),'first step')
        base=base.float()
        def gather(key,a):
            rec=package(a.to(t.bfloat16).float(),ids)
            output.setdefault(key,[]).append(rec)
        gather('base',base)
        for meth,v in slopes.items():
            d=v[b]@W.T
            for key,coef in SCALES.items():gather(key+'_'+meth,base+coef*d)
            if meth=='full':all_pos=d
            if meth=='last':end_only=d
        for key,coef in ARMS.items():
            if key not in SCALES:gather(key+'_full',base+coef*(end_only if key.startswith('last') else all_pos-end_only))
        sel=np.flatnonzero((idx>=n)&(idx<n+64))
        if len(sel):
            output.setdefault('oldIndex',[]).append(sel)
            sub=idx[sel]-n
            for key,v in [('oldEnd',end),('oldDirect',direct)]:
                gather(key,base[sub]+t.from_numpy(delta[sel]).cuda()[:,None]*(v[b][sub]@W.T))
        if n%256==192:log('readout',115+(n+64)*30//2048,145)
    output={key:np.concatenate(data) for key,data in output.items()}
    order=np.argsort(output.pop('oldIndex'))
    for key in ['oldEnd','oldDirect']:output[key]=output[key][order]
    need(all(np.isfinite(y).all() for y in output.values()),'risk')
    np.savez(D/'prediction.npz',**output)
    log('sealed_inputs',145,145)
def run(q,s):
    import os
    os.environ.update(CUDA_CACHE_DISABLE='1',USE_PYTORCH_KERNEL_CACHE='0')
    import torch as t
    with t.no_grad():
        old,net,log=startup(q,D,3600)
        rows=q['cases']
        snapshot(rows,net,old,log,s)
        B,z,col=capture(rows,net,old,log,s)
        states=advance(net,old,log,rows,B,z,col)
        prediction(q,net,old,log,z,col,states)

"""Pointwise mixed B34 swaps, recipients keep their complete prefix. No parameter edits."""
from p4464_cross import (np,D,PF,PLAN,ARMS,CLAMP,NINE,src,parent,save,need,file_sha,runtime_identity,check_write,r,u)
import time
def run(q,sel):
    import torch as t
    import psutil
    import p4440_order as old
    old.t=t
    t.manual_seed(4440)
    proc=psutil.Process()
    start=time.monotonic()
    def log(step,i,n):
        sec=time.monotonic()-start
        msg=(f'{parent.now()} {step} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} peak_host_MiB={proc.memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (D/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        if sec>=2700:raise TimeoutError('budget')
        check_write(D,2*2**30)
        need(min(parent.ram())>=2*2**30 and t.cuda.mem_get_info()[0]>2*2**30,'guard')
    need(t.cuda.is_available() and t.cuda.is_bf16_supported() and min(parent.ram())>=9*2**30 and
         t.cuda.mem_get_info()[0]>=12*2**30,'initial resources')
    old.log=log
    log('start',0,1)
    save(D/'runtime.json',dict(machine=t.cuda.get_device_name(),runtime=runtime_identity(),plan=file_sha(PLAN),
         receipt=file_sha(PF),snapshot=q['snapshot'],seed=4440))
    choices=q['design']['choices']
    ids=sum(choices,[])
    rows=q['cases']
    idx=np.array(sel['indices'])
    count=len(idx)
    rows=[rows[j] for j in idx]
    def end(hs):return t.cat([v[:,-1] for v in hs])
    def state(i):return np.load(r.D/f'main_hs{i:02d}.npy',mmap_mode='r')[idx-256]
    def same(h,x,why):need(np.array_equal(old.bits(h),x),why)
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        batch=t.arange(8,device='cuda')[:,None]
        ix=t.arange(count,device='cuda')^1
        inputs=[old.inputs(net,rows[i:i+8]) for i in range(0,count,8)]
        hs=[v[0] for v in inputs]
        groups=[v[1:] for v in inputs]
        del inputs
        def replay(i):
            v=t.cat([x[batch,pos] for x,(_,_,pos) in zip(hs,groups,strict=True)])
            same(v,state(i),f'hs{i}')
        for i in range(34):
            replay(i)
            with net.block(i) as layer:
                hs=[old.apply(layer,x,m,rot) for x,(m,rot,_) in zip(hs,groups,strict=True)]
            if i%5==4:log('prefix',i+1,94)
        replay(34)
        np.save(D/'hs34.npy',old.bits(t.cat(hs)),allow_pickle=False)
        with net.block(34) as layer:
            post=[];product=[];write=[];gate=[];up=[]
            def take(dst):
                def hook(_,args,out):dst.append(out[:,-1,NINE].clone())
                return hook
            def capture(_,args,out):
                product.append(args[0][:,-1].clone())
                write.append(out[:,-1].clone())
            def residual(_,args):post.append(args[0][:,-1].clone())
            with layer.mlp.down_proj.register_forward_hook(capture),layer.post_attention_layernorm.register_forward_pre_hook(residual),layer.mlp.up_proj.register_forward_hook(take(up)),layer.mlp.gate_proj.register_forward_hook(take(gate)):
                hs=[old.apply(layer,x,m,rot) for x,(m,rot,_) in zip(hs,groups,strict=True)]
            replay(35)
            z=t.cat(product);res=t.cat(post);w=t.cat(write)
            same(z,u.source('B34','product')[idx],'z')
            same(res,u.source('B34','post')[idx],'post')
            need(t.equal(res+w,end(hs)),'MLP addition')
            def pointwise(v,fn):
                return t.cat([fn(s[:,None].expand(-1,64,-1).contiguous())[:,-1].clone() for s in v.split(8)])
            mlp=layer.mlp
            need(t.equal(pointwise(res[ix],lambda v:mlp(layer.post_attention_layernorm(v))),w[ix]),'intact donor')
            need(t.equal(pointwise(z,mlp.down_proj),w),'native write')
            active=dict(base=res+w,mlp=res+w[ix],residual=res[ix]+w,all=res[ix]+w[ix])
            W=mlp.down_proj.weight
            scale=W[:,9998].float().norm()/W[:,15391].float().norm()
            delta=z[ix,9998].float()-z[:,9998].float()
            control=(z[:,15391].float()+delta*scale).bfloat16()
            np.savez(D/'native.npz',z=old.bits(z[:,NINE]),up=old.bits(t.cat(up)),gate=old.bits(t.cat(gate)),
                     post=old.bits(res),write=old.bits(w),control=old.bits(control),scale=scale.cpu().numpy())
            for code,which in [('unit',[9998]),('nine',NINE),('matched',[15391])]:
                v=z.clone()
                if code=='matched':v[:,15391]=control
                else:v[:,which]=z[ix][:,which]
                active[code]=res+pointwise(v,mlp.down_proj)
            need(set(active)==set(ARMS),'arms')
        log('mixed',35,94)
        for i in range(35,40):
            np.savez(D/f'hs{i}.npz',**{k:old.bits(v) for k,v in active.items()})
            with net.block(i) as layer:
                att=[];write=[]
                def record(dst):
                    def hook(_,args,out):dst.append(out[:,-1].clone())
                    return hook
                with layer.self_attn.o_proj.register_forward_hook(record(att)),layer.mlp.down_proj.register_forward_hook(record(write)):
                    natural=[old.apply(layer,v,m,rot) for v,(m,rot,_) in zip(hs,groups,strict=True)]
                att=t.cat(att);write=t.cat(write)
                need(t.equal(active['base']+att+write,end(natural)),'two additions')
                np.savez(D/f'write{i}.npz',att=old.bits(att),mlp=old.bits(write))
                active['base']=end(natural)
                if i in [36,39]:
                    for part in ['mlp','att']:active[part+str(i)]=active['unit']
                for key in list(active):
                    if key=='base':continue
                    out=[];checks=[]
                    for j,(x,(mask,rot,_)) in enumerate(zip(hs,groups,strict=True)):
                        v=x.clone()
                        block=slice(j*8,j*8+8)
                        v[:,-1]=active[key][block]
                        def replace(_,args,y):
                            result=y.clone()
                            result[:,-1]=(att if key.startswith('att') else write)[block]
                            return result
                        if key in ['att'+str(i),'mlp'+str(i)]:
                            sub=layer.self_attn.o_proj if key.startswith('att') else layer.mlp.down_proj
                            with sub.register_forward_hook(replace):y=old.apply(layer,v,mask,rot)
                        else:y=old.apply(layer,v,mask,rot)
                        checks.append(t.all(y[:,:-1]==natural[j][:,:-1]))
                        out.append(y[:,-1].clone())
                    need(t.stack(checks).all().item(),'prefix invariant')
                    active[key]=t.cat(out)
                hs=natural
                replay(i+1)
                log('post'+str(i),35+10*(i-34),94)
        np.savez(D/'hs40.npz',**{k:old.bits(v) for k,v in active.items()})
        original=np.load(r.D/'main_logits.npy',mmap_mode='r')
        need(set(active)==set(ARMS+CLAMP),'coverage')
        for key,x in active.items():
            scores=[];raw=[]
            for i,v in enumerate(x.split(64)):
                n=len(v)
                if n!=64:v=t.cat([v,x[:64-n]])
                l=net.logits(v)
                if key=='base':same(l[:n],original[idx[64*i:64*i+n]-256],'logits')
                y=l.float()
                values,index=y.topk(2,1)
                cls=t.stack([t.logsumexp(y[:,h],1) for h in choices],1)
                scores.append(t.cat([cls,index,values,t.logsumexp(y,1,keepdim=True)],1)[:n].cpu().numpy())
                raw.append(y[:n,ids].cpu().numpy())
            data=dict(raw=np.concatenate(raw),scores=np.concatenate(scores))
            if key=='base':
                for k,v in data.items():need(np.array_equal(v,u.source('base',k)[idx]),'baseline '+k)
            np.savez(D/(key+'.npz'),**data)
        log('done',94,94)

"""P4462 layer streaming. Reuse natural prefix in every arm, overwrite only its final position."""
import time
from contextlib import ExitStack
from p4462_path import (np,D,PF,PLAN,ARMS,CLAMP,PANELS,NINE,parent,save,need,file_sha,cap,
                       runtime_identity,check_write)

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
    count=len(rows)
    def readout(x):
        raw=[]
        scores=[]
        for l in x.split(64):
            n=len(l)
            if n<64:l=t.cat([l,x[:64-n]])
            logits=net.logits(l)[:n].float()
            values,tokens=logits.topk(2,1)
            cls=t.stack([t.logsumexp(logits[:,z],1) for z in choices],1)
            scores.append(t.cat([cls,tokens,values,t.logsumexp(logits,1,keepdim=True)],1).cpu().numpy())
            raw.append(logits[:,ids].cpu().numpy())
        return dict(scores=np.concatenate(scores),raw=np.concatenate(raw))
    select=np.array(sel['indices'])
    def load(name,key,index=None):
        parts=[]
        for _,path,_n in PANELS:
            with np.load(path/(name+'.npz')) as f:
                arr=f[key]
                parts.append(arr if index is None else arr[index])
        return np.concatenate(parts)[select]
    def gpu(y):return t.from_numpy(y).view(t.bfloat16).cuda()
    def end(hs):return t.cat([x[:,-1] for x in hs])
    def same(tensor,x,label):need(np.array_equal(old.bits(tensor),x),label)
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        groups=[old.inputs(net,rows[i:i+8])[1:] for i in range(0,count,8)]
        ix=t.arange(count,device='cuda')^1
        hs=list(gpu(load('before_b33','hidden')).split(8))
        same(end(hs),load('states_32','states',1)[:,-1],'hs33')
        with net.block(33) as layer:
            hs=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(hs,groups,strict=True)]
        same(end(hs),load('states_32','states',2)[:,-1],'hs34')
        log('B33',1,50)
        with net.block(34) as layer:
            post=[]
            product=[]
            write=[]
            def capture(_,args,out):
                product.append(args[0][:,-1].clone())
                write.append(out[:,-1].clone())
            def residual(_,args):post.append(args[0][:,-1].clone())
            with layer.mlp.down_proj.register_forward_hook(capture),layer.post_attention_layernorm.register_forward_pre_hook(residual):
                hs=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(hs,groups,strict=True)]
            z=t.cat(product)
            res=t.cat(post)
            w=t.cat(write)
            same(z,load('natural_b34','product',0),'full z')
            need(t.equal(res+w,end(hs)),'MLP addition')
            np.savez(D/'native.npz',z=old.bits(z[:,NINE]),post=old.bits(res),write=old.bits(w))
            active={'base':end(hs)}
            for code,subset in [('unit',[9998]),('control',[15391]),('eight',NINE[:-1]),('nine',NINE),('rest',NINE)]:
                swap=z[ix].clone() if code=='rest' else z.clone()
                swap[:,subset]=z[:,subset] if code=='rest' else z[:,subset][ix]
                # down_proj is pointwise in position. Keep native (8,64,width) GEMM and verify identical natural replay.
                def project(data):
                    return t.cat([layer.mlp.down_proj(batch[:,None].expand(-1,64,-1).contiguous())[:,-1].clone()
                                  for batch in data.split(8)])
                if code=='unit':need(t.equal(project(z),w),'pointwise replay')
                active[code]=res+project(swap)
            active['mlp']=res+w[ix]
            active['all']=active['base'][ix]
        log('B34',2,50)
        cuts={}
        for i in range(35,41):
            same(active['base'],load('base','states',i-35),'base '+str(i))
            np.savez(D/f'hs{i}.npz',**{k:old.bits(v) for k,v in active.items()})
            if i==40:break
            for key in CLAMP:cuts[key+str(i)]=active[key]
            with net.block(i) as layer:
                att=[]
                mlp=[]
                def grab(v):
                    def cb(_,args,out):v.append(out[:,-1].clone())
                    return cb
                with layer.self_attn.o_proj.register_forward_hook(grab(att)),layer.mlp.down_proj.register_forward_hook(grab(mlp)):
                    natural=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(hs,groups,strict=True)]
                att=t.cat(att)
                mlp=t.cat(mlp)
                need(t.equal(active['base']+att+mlp,end(natural)),'two additions')
                np.savez(D/f'writes{i}.npz',attention=old.bits(att),mlp=old.bits(mlp))
                for code,x in cuts.items():cuts[code]=x+att+mlp
                active['base']=end(natural)
                for ai,code in enumerate(ARMS[1:],1):
                    checks=[]
                    states=[]
                    for b,(x,(mask,rot,_)) in enumerate(zip(hs,groups,strict=True)):
                        v=x.clone()
                        v[:,-1]=active[code][8*b:8*b+8]
                        h=old.apply(layer,v,mask,rot)
                        checks.append(t.all(h[:,:-1]==natural[b][:,:-1]))
                        states.append(h[:,-1].clone())
                    need(t.stack(checks).all().item(),'prefix')
                    active[code]=t.cat(states)
                    if ai in (3,7):log(f'B{i}_{code}',2+(i-35)*8+ai+1,50)
                hs=natural
        np.savez(D/'clamped.npz',**{k:old.bits(v) for k,v in cuts.items()})
        for i,(key,x) in enumerate({**active,**cuts}.items()):
            out=readout(x)
            if key=='base':
                for k,v in out.items():need(np.array_equal(v,load('base',k)),'replay '+k)
            np.savez(D/(key+'_logits.npz'),**out)
            if i%5==0:log('logits_'+key,42+int(8*(i+1)/18),50)
        log('done',50,50)

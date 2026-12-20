"""P4461 layer streaming. Reuse natural prefix in every arm, overwrite only its final position."""
import time
from contextlib import ExitStack
from p4461_heads import heads,c,u
from p4461_heads import (np,D,PF,PLAN,ARMS,LAYERS,NINE,parent,save,need,file_sha,cap,
                       runtime_identity,check_write)

def run(q,sel,selection):
    import torch as t
    import psutil
    import p4440_order as old
    old.t=t
    t.manual_seed(4440)
    proc=psutil.Process()
    clock=time.monotonic()
    def log(step,i,n):
        sec=time.monotonic()-clock
        msg=(f'{parent.now()} {step} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} peak_host_MiB={proc.memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (D/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        if sec>=1800:raise TimeoutError('budget')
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
            logits=net.logits(l).float()
            values,tokens=logits.topk(2,1)
            cls=t.stack([t.logsumexp(logits[:,z],1) for z in choices],1)
            scores.append(t.cat([cls,tokens,values,t.logsumexp(logits,1,keepdim=True)],1).cpu().numpy())
            raw.append(logits[:,ids].cpu().numpy())
        return dict(scores=np.concatenate(scores),raw=np.concatenate(raw))
    def check_state(hs,i):
        field=old.bits(t.cat([x[arange,pos] for x,(_,_,pos) in zip(hs,groups,strict=True)]))
        states.append(field)
        if len(states)==8 or i==40:
            offset=i+1-len(states)
            for k,name in enumerate(['old0','old1','A','B']):
                path=c.PANELS[[0,0,1,2][k]][1]
                local=np.array(sel['test'][k*160:(k+1)*160])-[0,0,640,1280][k]
                with np.load(path/f'states_{offset:02d}.npz') as f:
                    need(np.array_equal(f['states'][:,local],np.stack([x[k*160:(k+1)*160] for x in states])),'natural '+name+str(i))
            states.clear()
        return field[:,-1].copy()
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        inputs=[old.inputs(net,rows[i:i+8]) for i in range(0,count,8)]
        groups=[v[1:] for v in inputs]
        hs=[v[0] for v in inputs]
        del inputs
        arange=t.arange(8,device='cuda')[:,None]
        states=[]
        check_state(hs,0)
        active={}
        total=23+17*len(ARMS)
        steps=0
        for i in range(40):
            if i==23:
                active={k:t.cat([x[:,-1] for x in hs]) for k in ARMS[1:]}
            if i in LAYERS:
                with np.load(c.D/f'base_{i+1}.npz') as f:
                    ref=t.from_numpy(f['head'][sel['test']]).view(t.bfloat16).cuda().reshape(count,40,128)
            with net.block(i) as layer:
                natural=[]
                for code in ['base',*active]:
                    current=[]
                    stash={}
                    def hook(key,inp=False,subset=False):
                        def collect(mod,args,out):
                            value=(args[0] if inp else out)[:,-1]
                            if subset:value=value[:,NINE]
                            stash.setdefault(key,[]).append(value.clone())
                        return collect
                    with ExitStack() as stack:
                        if i in LAYERS and code!='base':
                            ix=heads(selection,code,i)
                            if ix:
                                indices=t.tensor(ix,device='cuda')
                                donor=ref[t.tensor(sel[code[0]],device='cuda')][:,indices]
                                def mix(mod,args):
                                    x=args[0].clone()
                                    x[:,-1].view(8,40,128)[:,indices]=donor[8*j:8*j+8]
                                    return (x,)
                                stack.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(mix))
                        if code=='base' and i in LAYERS:
                            stack.enter_context(layer.self_attn.o_proj.register_forward_hook(hook('head',True)))
                            stack.enter_context(layer.post_attention_layernorm.register_forward_hook(hook('post',True)))
                        if i==34:
                            for mod,label,before in [(layer.mlp.act_fn,'gate',False),(layer.mlp.up_proj,'up',False),
                                                     (layer.mlp.down_proj,'product',True)]:
                                stack.enter_context(mod.register_forward_hook(hook(label,before,True)))
                        same=[]
                        for j,(x,(mask,rot,_)) in enumerate(zip(hs,groups,strict=True)):
                            if code!='base':
                                x=x.clone()
                                x[:,-1]=active[code][8*j:8*j+8]
                            out=old.apply(layer,x,mask,rot)
                            if code=='base':natural.append(out)
                            else:
                                same.append(t.all(out[:,:-1]==natural[j][:,:-1]))
                                current.append(out[:,-1].clone())
                    extra={k:old.bits(t.cat(parts)) for k,parts in stash.items()}
                    if code=='base':
                        state=check_state(natural,i+1)
                        if i in LAYERS:
                            need(np.array_equal(extra['head'],old.bits(ref.reshape(count,-1))),'natural heads')
                            extra={}
                    else:
                        need(t.stack(same).all().item(),'prefix drift')
                        active[code]=t.cat(current)
                        state=old.bits(active[code])
                    if code!='base' or extra:
                        np.savez(D/f'{code}_{i+1}.npz',state=state,**extra)
                    steps+=1
                    if steps%5==0 or steps==total:log(f'B{i}_{code}',steps,total)
                hs=natural
        need(steps==total and list(active)==ARMS[1:],'coverage')
        active['base']=t.cat([x[:,-1] for x in hs])
        for code,x in active.items():
            np.savez(D/(code+'_logits.npz'),**readout(x))
        log('outputs',total,total)

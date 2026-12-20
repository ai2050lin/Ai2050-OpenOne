"""P4462 layer streaming. Reuse natural prefix in every arm, overwrite only its final position."""
import time
from contextlib import ExitStack
from p4462_follow import (np,D,PF,PLAN,ARMS,TESTS,u,w,PANELS,NINE,parent,save,need,file_sha,cap,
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
            logits=net.logits(l).float()
            values,tokens=logits.topk(2,1)
            cls=t.stack([t.logsumexp(logits[:,z],1) for z in choices],1)
            scores.append(t.cat([cls,tokens,values,t.logsumexp(logits,1,keepdim=True)],1)[:n].cpu().numpy())
            raw.append(logits[:n,ids].cpu().numpy())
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
        total=2+5*len(ARMS)
        for i in [33,34]:
            with net.block(i) as layer:
                hs=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(hs,groups,strict=True)]
            log(f'prefix_B{i}',i-32,total)
        with np.load(w.D/'hs35.npz') as f:
            same(end(hs),f['base'],'natural')
            origins={k:gpu(f[k]) for k in ('unit','control')}
        active={code:origins[code.split('_')[0]] for code in ARMS[1:]}
        active['base']=end(hs)
        for i in range(35,40):
            with np.load(w.D/f'writes{i}.npz') as f:
                att=gpu(f['attention'])
                mlp=gpu(f['mlp'])
            nxt={}
            with net.block(i) as layer:
                for j,code in enumerate(ARMS):
                    aa,mm=TESTS[code.split('_')[1]] if code!='base' else ([],[])
                    current=[]
                    checks=[]
                    def enforce(ref):
                        def cb(mod,args,out):
                            out[:,-1]=ref[8*b:8*b+8]
                            return out
                        return cb
                    with ExitStack() as stack:
                        if i in aa:stack.enter_context(layer.self_attn.o_proj.register_forward_hook(enforce(att)))
                        if i in mm:stack.enter_context(layer.mlp.down_proj.register_forward_hook(enforce(mlp)))
                        if code=='base':natural=[]
                        for b,(x,(mask,rot,_)) in enumerate(zip(hs,groups,strict=True)):
                            v=x.clone()
                            v[:,-1]=active[code][8*b:8*b+8]
                            h=old.apply(layer,v,mask,rot)
                            if code=='base':natural.append(h)
                            else:checks.append(t.all(h[:,:-1]==natural[b][:,:-1]))
                            current.append(h[:,-1].clone())
                    if checks:need(t.stack(checks).all().item(),'unchanged prefix')
                    nxt[code]=t.cat(current)
                    if j%5==0 or j==len(ARMS)-1:log(f'B{i}_{code}',2+(i-35)*len(ARMS)+j+1,total)
            hs=natural
            with np.load(w.D/f'hs{i+1}.npz') as f:
                for code,key in [('base','base'),('unit_free','unit'),('control_free','control')]:
                    same(nxt[code],f[key],code)
            for k in ('unit','control'):
                need(t.equal(nxt[k+'_both'],active[k+'_both']+att+mlp),'both')
            np.savez(D/f'hs{i+1}.npz',**{k:old.bits(x) for k,x in nxt.items()
                if k not in ['base','unit_free','control_free']})
            active=nxt
        with np.load(w.D/'clamped.npz') as f:same(active['unit_both'],f['unit35'],'clamped')
        for code,x in active.items():
            out=readout(x)
            anchor=dict(base='base',unit_free='unit',control_free='control',unit_both='unit35').get(code)
            if anchor:
                with np.load(u.D/(anchor+'_logits.npz')) as f:
                    need(all(np.array_equal(f[k],v) for k,v in out.items()),'replay '+anchor)
            else:np.savez(D/(code+'_logits.npz'),**out)
        log('done',total,total)

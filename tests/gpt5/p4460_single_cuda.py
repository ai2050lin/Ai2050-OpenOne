"""Tail replay after loading P4455/6 all-position prefixes. Only the final product vector can be replaced."""
import os,time
from contextlib import ExitStack
from p4460_single import (np,D,PF,PLAN,ARMS,OLD,PANELS,NINE,DATA,load_data,parent,save,need,file_sha,cap,
                       runtime_identity,check_write)

def run(q,sel):
    os.environ['AI2050_TEST_WORK_DIR']=str(D)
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
        if sec>=1800:raise TimeoutError('budget')
        check_write(D,2*2**30)
        need(min(parent.ram())>=2*2**30 and t.cuda.mem_get_info()[0]>2*2**30,'guard')
    need(t.cuda.is_available() and t.cuda.is_bf16_supported() and min(parent.ram())>=9*2**30 and
         t.cuda.mem_get_info()[0]>=12*2**30,'initial resources')
    old.log=log
    log('start',0,1)
    save(D/'runtime.json',dict(machine=t.cuda.get_device_name(),runtime=runtime_identity(),plan=file_sha(PLAN),
         receipt=file_sha(PF),snapshot=q['snapshot'],seed=4440))
    def bf(x):return t.from_numpy(np.ascontiguousarray(x)).view(t.bfloat16).cuda()
    choices=q['design']['choices']
    ids=sum(choices,[])
    def calculate(panel,rows,step):
        name,source,n=panel
        groups=[old.inputs(net,rows[j:j+8]) for j in range(0,n,8)]
        def apply(i,h):return [old.apply(layers[i],x,m,r) for x,(_,m,r,_) in zip(h,groups,strict=True)]
        with np.load(source/'before_b33.npz') as data:h=list(bf(data['hidden']).split(8))
        cursor=[0]
        original=apply(33,h)
        del h
        grab=cap.Capture([r['case_id'] for r in rows],['base'],8,None)
        with grab.hooks(layers[34]):out=apply(34,original)
        a=grab.finish()
        cap.verify(a)
        with np.load(source/'natural_b34.npz') as ref:
            need(all(np.array_equal(v,ref[k]) for k,v in a.items()),'B34 replay')
        prefix=[x[:,:-1].clone() for x in out]
        native=bf(a['product'][0])
        post=bf(a['post'][0])
        with np.load(DATA/(name+'_swap_b34.npz')) as f:
            src=[{k:bf(table[k][0][:,NINE]) for k in ['up','gate']} for table in [a,f]]
        del a,out
        log(name+'_captured',step,3*len(ARMS))
        for i,code in enumerate(ARMS):
            b=int(code=='full' or code.endswith('o'))
            up=src[b]['up'].clone()
            gate=src[b]['gate'].clone()
            if code not in ['base','full']:
                j=NINE.index(sel[code[0]])
                up[:,j]=src[int(code[1])]['up'][:,j]
                gate[:,j]=src[int(code[2])]['gate'][:,j]
            target=up*gate
            change=native.clone()
            change[:,NINE]=target
            cursor[0]=0
            def mix(mod,args):
                j=cursor[0]
                cursor[0]+=8
                x=args[0].clone()
                need(t.equal(x[:,-1],native[j:j+8]),'original products')
                x[:,-1]=change[j:j+8]
                return (x,)
            writes=[]
            def record(mod,args,out):writes.append(out[:,-1].clone())
            down=layers[34].mlp.down_proj
            with down.register_forward_pre_hook(mix),down.register_forward_hook(record):
                active=apply(34,original)
            need(cursor[0]==n and all(t.equal(x[:,:-1],y) for x,y in zip(active,prefix,strict=True)),'prefix intervention')
            write=t.cat(writes)
            need(t.equal(post+write,t.cat([x[:,-1] for x in active])),'residual addition')
            states=[]
            for j in range(34,40):
                if j>34:active=apply(j,active)
                states.append(old.bits(t.cat([x[:,-1] for x in active])))
            raw=[]
            scores=[]
            for x in t.cat([a[:,-1] for a in active]).split(64):
                v=net.logits(x).float()
                cls=t.stack([t.logsumexp(v[:,z],1) for z in choices],1)
                values,tokens=v.topk(2,1)
                scores.append(t.cat([cls,tokens,values,t.logsumexp(v,1,keepdim=True)],1).cpu().numpy())
                raw.append(v[:,ids].cpu().numpy())
            result=dict(states=np.stack(states),scores=np.concatenate(scores),raw=np.concatenate(raw),
                        up=old.bits(up),gate=old.bits(gate),product=old.bits(target))
            if code in OLD:
                ref=load_data(panel,code)
                for k,x in result.items():need(np.array_equal(x[:,-1] if k in ['up','gate','product'] else x,ref[k]),name+' '+code+' replay '+k)
            else:np.savez(D/(name+'_'+code+'.npz'),**result,write=old.bits(write))
            del result,active
            log(name+'_'+code,step+i+1,3*len(ARMS))
    with t.inference_mode(),ExitStack() as stack:
        net=old.Stream(q['snapshot'])
        layers={i:stack.enter_context(net.block(i)) for i in range(33,40)}
        j=0
        for i,panel in enumerate(PANELS):
            n=panel[-1]
            calculate(panel,q['cases'][j:j+n],i*len(ARMS))
            j+=n
            t.cuda.empty_cache()
        need(j==len(q['cases']),'coverage')

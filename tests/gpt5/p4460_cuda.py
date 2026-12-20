"""Tail replay after loading P4455/6 all-position prefixes. Only the final product vector can be replaced."""
import os,time
from contextlib import ExitStack
from p4460_path import (np,D,PF,PLAN,ARMS,OLD,PANELS,NINE,OLD_DIR,DATA,load_data,parent,save,need,file_sha,cap,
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
    def same_prefix(a,c):
        return all(t.equal(x[:,:-1],y[:,:-1]) for x,y in zip(a,c,strict=True))
    def calculate(panel,rows,step):
        name,source,n=panel
        groups=[old.inputs(net,rows[j:j+8]) for j in range(0,n,8)]
        def apply(i,h):return [old.apply(layers[i],x,m,r) for x,(_,m,r,_) in zip(h,groups,strict=True)]
        with np.load(source/'before_b33.npz') as data:h=list(bf(data['hidden']).split(8))
        with np.load(source/'natural_b33.npz') as data:z=bf(data['product'][0])
        cursor=[0]
        original=apply(33,h)
        originalZ=z
        donor=z.view(n//2,2,-1).flip(1).reshape(n,-1)
        variants={}
        for pattern in ['base','full','one','top','size','rest']:
            if pattern=='base':
                active=original
            else:
                if pattern=='full':
                    replacement=donor
                else:
                    units=sel['top' if pattern=='rest' else pattern]
                    replacement=(donor if pattern=='rest' else z).clone()
                    replacement[:,units]=(z if pattern=='rest' else donor)[:,units]
                cursor[0]=0
                def transfer(mod,args):
                    j=cursor[0]
                    cursor[0]+=8
                    x=args[0].clone()
                    need(t.equal(x[:,-1],originalZ[j:j+8]),'B33 input')
                    x[:,-1]=replacement[j:j+8]
                    return (x,)
                with layers[33].mlp.down_proj.register_forward_pre_hook(transfer):
                    active=apply(33,h)
                need(cursor[0]==n and same_prefix(active,original),'B33 prefix')
            state=old.bits(t.cat([x[:,-1] for x in active]))
            if pattern=='full':
                with np.load(OLD_DIR/(name+'_all.npz')) as f:need(np.array_equal(state,f['b33']),'whole interchange')
            grab=cap.Capture([r['case_id'] for r in rows],['base'],8,None)
            with grab.hooks(layers[34]):out=apply(34,active)
            a=grab.finish()
            cap.verify(a)
            if pattern=='base':
                prefix=[x[:,:-1].clone() for x in out]
                native=bf(a['product'][0])
                post=bf(a['post'][0])
            else:
                need(all(t.equal(x[:,:-1],y) for x,y in zip(out,prefix,strict=True)),'B34 prefix')
            if pattern in ('base','full'):
                refpath=source/'natural_b34.npz' if pattern=='base' else DATA/(name+'_swap_b34.npz')
                with np.load(refpath) as ref:need(all(np.array_equal(v,ref[k]) for k,v in a.items()),'B34 replay')
            else:np.savez(D/(name+'_field_'+pattern+'.npz'),**a,b33=state)
            variants[pattern]={k:bf(a[k][0][:,NINE]) for k in ['up','gate','product']}
            del a,out,active
        del h,donor,z,originalZ
        log(name+'_captured',step,3*len(ARMS))
        for i,code in enumerate(ARMS):
            up=variants['full' if code=='up' else 'base' if code=='gate' else code]['up']
            gate=variants['full' if code=='gate' else 'base' if code=='up' else code]['gate']
            target=up*gate
            if code in variants:need(t.equal(target,variants[code]['product']),'product mix')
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

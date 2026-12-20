"""Tail replay after loading P4455/6 all-position prefixes. Only the final product vector can be replaced."""
import os,time
from contextlib import ExitStack
from p4458_exchange import (np,D,PF,PLAN,ARMS,PANELS,calibrated,parent,save,need,file_sha,cap,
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
        with np.load(source/'natural_b33.npz') as data:bits=data['product'][0]
        z=bf(bits)

        down=layers[33].mlp.down_proj
        cols={k:down.weight[:,sel[k]].T.float().cpu().numpy() for k in ['top16','ctrl0','ctrl1']}
        changes=calibrated(bits,cols,sel)
        np.savez(D/(name+'_dose.npz'),**changes,**{'column_'+k:v for k,v in cols.items()})
        with np.load(source/'base.npz') as ref:reference={k:ref[k] for k in ref.files}
        with np.load(source/'natural_b33.npz') as f:expected=bf(f['output'][0])
        for i,arm in enumerate(ARMS):
            cursor=[0]
            replacement=z.clone()
            if arm=='all':
                replacement=z[t.arange(n,device='cuda')^1]
            elif arm not in ('base','sham'):
                replacement[:,sel[arm]]=bf(changes[arm]) if arm.startswith('ctrl') else z[t.arange(n,device='cuda')^1][:,sel[arm]]
            def edit(mod,args):
                j=cursor[0]
                cursor[0]+=8
                x=args[0].clone()
                need(t.equal(x[:,-1],z[j:j+8]),'natural B33 input')
                if arm!='base':x[:,-1]=replacement[j:j+8]
                need(t.equal(x[:,-1],replacement[j:j+8]),'B33 swap')
                return (x,)
            with down.register_forward_pre_hook(edit):active=apply(33,h)
            need(cursor[0]==n,'rows')
            if i==0:base=active
            need(same_prefix(active,base),'B33 prefix')
            state=old.bits(t.cat([x[:,-1] for x in active]))
            if i<=1:need(t.equal(bf(state),expected),'B33 replay')
            grab=cap.Capture([r['case_id'] for r in rows],['base'],8,None)
            with grab.hooks(layers[34]):active=apply(34,active)
            buf=grab.finish()
            cap.verify(buf)
            fields={k:buf[k][0,:,9998].copy() for k in ['up','product','gate']}
            del buf
            states=[]
            for j in range(34,40):
                if j>34:active=apply(j,active)
                states.append(old.bits(t.cat([x[:,-1] for x in active])))
            raw=[]
            scores=[]
            for x in t.cat([v[:,-1] for v in active]).split(64):
                v=net.logits(x).float()
                cls=t.stack([t.logsumexp(v[:,idx],1) for idx in choices],1)
                values,tokens=v.topk(2,1)
                scores.append(t.cat([cls,tokens,values,t.logsumexp(v,1,keepdim=True)],1).cpu().numpy())
                raw.append(v[:,ids].cpu().numpy())
            result=dict(states=np.stack(states),raw=np.concatenate(raw),scores=np.concatenate(scores),**fields)
            if i<=1:
                for k,v in result.items():need(np.array_equal(reference[k],v),name+' '+arm+' replay '+k)
            else:np.savez(D/(name+'_'+arm+'.npz'),b33=state,**result)
            del active,result
            log(name+'_'+arm,step+i+1,len(PANELS)*len(ARMS))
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

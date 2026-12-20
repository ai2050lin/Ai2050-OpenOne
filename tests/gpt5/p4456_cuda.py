"""Replay B33..39 with fixed native groups; optionally stream a new panel while storing all layers."""
import os,time
from contextlib import ExitStack
import p4456_basis as b
from p4456_basis import (np,cap,prev,parent,save,read,need,file_sha,check_write,scaled,runtime_identity)
from p4455_scores import f64

def run(q,path,sel,arms,source,plan,pf,scope,*,fresh=False,gate=None):
    os.environ['AI2050_TEST_WORK_DIR']=str(path)
    import torch as t
    import psutil
    import p4440_order as old
    old.t=t
    t.manual_seed(4440)
    proc=psutil.Process()
    start=time.monotonic()
    def log(stage,i,n):
        sec=time.monotonic()-start
        eta=round(sec*(n-i)/i,2) if i else None
        msg=(f'{parent.now()} {stage} {i}/{n} elapsed_s={sec:.1f} ETA_s={eta} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} peak_host_MiB={proc.memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (path/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        if sec>=1800:raise TimeoutError('time limit')
        check_write(path,2*2**30)
        need(min(parent.ram())>=2*2**30 and t.cuda.mem_get_info()[0]>2*2**30,'memory guard')
    need(t.cuda.is_available() and t.cuda.is_bf16_supported() and min(parent.ram())>=9*2**30 and
         t.cuda.mem_get_info()[0]>=12*2**30,'preflight resources')
    old.log=log
    log('start',0,1)
    rows=q['cases']
    n=len(rows)
    need(n%8==0,'batch')
    save(path/'questions.json',q)
    save(path/'runtime.json',dict(machine=t.cuda.get_device_name(),runtime=runtime_identity(),plan=file_sha(plan),preflight=file_sha(pf),
         snapshot=q['snapshot'],precision='BF16 CUDA SDPA left pad 64 batch 8',seed=4440,scope=scope))
    def bf(x):return t.from_numpy(np.ascontiguousarray(x)).view(t.bfloat16).cuda()
    choices=q['design']['choices']
    ids=sum(choices,[])
    fields=[]
    def record(h,layer):
        if not fresh:return
        fields.append(old.bits(t.cat([x[t.arange(8,device='cuda')[:,None],p] for x,(_,_,_,p) in zip(h,groups,strict=True)])))
        if len(fields)==8 or layer==40:
            np.savez(path/f'states_{layer-len(fields)+1:02d}.npz',states=np.stack(fields))
            fields.clear()
    def layerstep(layer,h):
        return [old.apply(layer,x,m,r) for x,(_,m,r,_) in zip(h,groups,strict=True)]
    def readout(h):
        scores=[]
        raw=[]
        for x in t.cat([a[:,-1] for a in h]).split(64):
            logits=engine.logits(x).float()
            cls=t.stack([t.logsumexp(logits[:,g],1) for g in choices],1)
            v,ix=logits.topk(2,1)
            scores.append(t.cat([cls,ix,v,t.logsumexp(logits,1,keepdim=True)],1).cpu().numpy())
            raw.append(logits[:,ids].cpu().numpy())
        return dict(scores=np.concatenate(scores),raw=np.concatenate(raw))
    def natural(i,layer,h):
        grab=cap.Capture([r['case_id'] for r in rows],['base'],8,None)
        with grab.hooks(layer):out=layerstep(layer,h)
        record(out,i+1)
        a=grab.finish()
        need(np.array_equal(old.bits(t.cat([x[:,-1] for x in out])),a['output'][0]),'residual')
        if fresh:np.savez(path/f'natural_b{i}.npz',**a)
        else:
            with np.load(source/f'natural_b{i}.npz') as ref:
                need(all(np.array_equal(ref[k],v) for k,v in a.items()),'native replay')
        return out,a
    def tail(h,name):
        states=[]
        for i in range(34,40):
            if i>34:
                h=layerstep(layers[i],h)
                if name=='base':record(h,i+1)
            states.append(old.bits(t.cat([x[:,-1] for x in h])))
        return dict(states=np.stack(states),**readout(h))
    with t.inference_mode(),ExitStack() as stack:
        engine=old.Stream(q['snapshot'])
        groups=[old.inputs(engine,rows[i:i+8]) for i in range(0,n,8)]
        if fresh:
            h=[x[0] for x in groups]
            record(h,0)
            for i in range(33):
                with engine.block(i) as layer:
                    if i in [31,32]:h,_=natural(i,layer,h)
                    else:
                        h=layerstep(layer,h)
                        record(h,i+1)
                if i%4==0:log('prefix',i+1,33)
            np.savez(path/'before_b33.npz',hidden=old.bits(t.cat(h)))
        else:
            need(read(source/'questions.json')==rows,'prompt alignment')
            with np.load(source/'before_b33.npz') as f:h=list(bf(f['hidden']).split(8))
        layers={i:stack.enter_context(engine.block(i)) for i in range(33,40)}
        h34,n33=natural(33,layers[33],h)
        h35,n34=natural(34,layers[34],h34)
        base=tail(h35,'base')
        if not fresh:
            with np.load(source/'base.npz') as r:
                need(all(np.array_equal(r[k],v) for k,v in base.items()),'base replay')
        base.update(up=n34['up'][0,:,9998],gate=n34['gate'][0,:,9998],product=n34['product'][0,:,9998])
        np.savez(path/'base.npz',**base)
        if gate is not None:gate(q,base)
        indices=sel['indices']
        ix=sorted(set(sum((indices[k] for k in ('match0','match1','positive')),[])))
        weight=np.zeros((17408,5120),np.float32)
        weight[ix]=layers[33].mlp.down_proj.weight[:,ix].T.float().cpu().numpy()
        changes,doses=scaled(n33['product'][0],weight,indices)
        np.savez(path/'controls.npz',**doses,**{'override_'+k:v for k,v in changes.items()},columns=weight[ix],ids=np.array(ix))
        del weight
        raw=bf(n33['product'][0])
        u=bf(base['up'])
        z=bf(n34['product'][0])
        log('base',1,len(arms))
        def same_prefix(a,ref):
            return all(t.equal(x[:,:-1],y[:,:-1]) for x,y in zip(a,ref,strict=True))
        def edit33(name):
            label='match'+name[-1] if name.startswith('equal') else 'positive' if name=='sham' else name
            group=indices[label]
            expected=raw.clone()
            if name!='sham':expected[:,group]=bf(changes[name]) if name in changes else 0
            cursor=[0]
            def change(mod,args):
                j=cursor[0]
                cursor[0]+=8
                x=args[0].clone()
                need(t.equal(x[:,-1],raw[j:j+8]),'B33 natural input')
                x[:,-1,group]=0
                x[:,-1,group]=expected[j:j+8,group]
                need(t.equal(x[:,-1],expected[j:j+8]),'B33 changed input')
                return (x,)
            with layers[33].mlp.down_proj.register_forward_pre_hook(change):
                a=layerstep(layers[33],h)
            need(cursor[0]==n and same_prefix(a,h34),'B33 prefix')
            return a
        def edit34(name,a,override):
            mlp=layers[34].mlp
            buf={'up':[],'gate':[],'product':[]}
            cursor=[0]
            target={'off':9998,'off15391':15391}.get(name)
            def hook(tag):
                def replace(mod,args,res):
                    j=cursor[0]
                    if override is not None and tag=='up':
                        res=res.clone()
                        res[:,-1,9998]=override[j:j+8]
                    buf[tag].append(res[:,-1,9998].clone())
                    return res
                return replace
            def collect(mod,args):
                j=cursor[0]
                x=args[0]
                if target is not None:
                    need(t.equal(x[:,-1],z[j:j+8]),'B34 original input')
                    x=x.clone()
                    x[:,-1,target]=0
                if a is h34:
                    expected=z[j:j+8].clone()
                    if target is not None:expected[:,target]=0
                    if override is not None:expected[:,9998]=override[j:j+8]*buf['gate'][-1]
                    need(t.equal(x[:,-1],expected),'B34 isolated operation')
                buf['product'].append(x[:,-1,9998].clone())
                cursor[0]+=8
                return (x,)
            with ExitStack() as hooks:
                hooks.callback(mlp.up_proj.register_forward_hook(hook('up')).remove)
                hooks.callback(mlp.act_fn.register_forward_hook(hook('gate')).remove)
                hooks.callback(mlp.down_proj.register_forward_pre_hook(collect).remove)
                active=layerstep(layers[34],a)
            need(cursor[0]==n and same_prefix(active,h35),'B34 prefix')
            output=tail(active,name)
            output.update({k:old.bits(t.cat(v)) for k,v in buf.items()})
            if override is not None:need(np.array_equal(output['up'],old.bits(override)),'up substitution')
            return output
        positive=None
        changed=None
        for j,k in enumerate(arms[1:],2):
            if k=='restore':a=positive
            elif k in ('only','off','off15391'):a=h34
            else:a=edit33(k)
            override=u if k=='restore' else changed if k=='only' else None
            out=edit34(k,a,override)
            if k=='positive':
                positive=a
                changed=bf(out['up'])
            if k=='sham':need(all(np.array_equal(base[l],out[l]) for l in out),'sham')
            if k=='restore':positive=None
            np.savez(path/(k+'.npz'),**out)
            log(k,j,len(arms))

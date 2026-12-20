"""Two-stage CUDA experiment. No central registration, upload, generation or model write."""
import os,time,traceback,json,gc
from contextlib import ExitStack
import p4455_panel as p
import p4455_scores as metrics
from p4455_panel import (src,c,file_sha,read,save,need,freeze,check_write,parent,cap,np,digest,
                          ROOT,D,PF,PLAN,ARMS,validate_plan,runtime_identity)
from shared.dist_protocol.mechanism_trace import GpuLease

def review(receipt):
    pf=read(PF)
    q=p.questions()
    plan=p.plan(q)
    need(plan==read(PLAN) and digest(plan)==pf['plan_sha256'] and receipt==pf['preflight_id'] and
         validate_plan(plan)==(pf['acquisition_key'],pf['analysis_key']),'protocol')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('running','completed')
                 for m in pf['matches']),'duplicate')
    need(src.inventory(src.D)==read(src.D/'index.json')['files'],'parent files')
    need(all(file_sha(p.PILOT/k)==v for k,v in read(p.PILOT/'index.json')['files'].items()),'retained pilot')
    return q

def cuda(q):
    os.environ['AI2050_TEST_WORK_DIR']=str(D)
    import torch as t
    import psutil
    import p4440_order as old
    t.manual_seed(4440)
    old.t=t
    start=time.monotonic()
    proc=psutil.Process()
    need(t.cuda.is_available() and t.cuda.is_bf16_supported() and t.cuda.mem_get_info()[0]>=12*2**30
         and min(parent.ram())>=9*2**30,'hardware')
    def log(stage,i,n):
        elapsed=time.monotonic()-start
        eta=round(elapsed*(n-i)/i,1) if i else 'pending'
        msg=(f'{parent.now()} {stage} {i}/{n} elapsed_s={elapsed:.1f} ETA_s={eta} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} '
             f'peak_host_MiB={proc.memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (D/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        if elapsed>=2700:raise TimeoutError('GPU cap')
        check_write(D,4*2**30)
        need(t.cuda.mem_get_info()[0]>2*2**30 and min(parent.ram())>2*2**30,'memory')
    old.log=log
    log('prepare',0,1)
    save(D/'runtime.json',dict(snapshot=q['snapshot'],gpu=t.cuda.get_device_name(),seed=4440,runtime=runtime_identity(),
         precision='CUDA BF16 stream, SDPA, 8x64 causal left pad',preflight=file_sha(PF),plan=file_sha(PLAN),scope=p.SCOPE))
    choices=q['design']['choices']
    ids=sum(choices,[])
    def bf(x):return t.from_numpy(np.ascontiguousarray(x)).view(t.bfloat16).cuda()
    def readout(last):
        scores=[]
        raw=[]
        for x in last.split(64):
            a=engine.logits(x).float()
            group=t.stack([t.logsumexp(a[:,g],1) for g in choices],1)
            v,ix=a.topk(2,1)
            scores.append(t.cat([group,ix,v,t.logsumexp(a,1,keepdim=True)],1).cpu().numpy())
            raw.append(a[:,ids].cpu().numpy())
        return dict(scores=np.concatenate(scores),raw=np.concatenate(raw))
    def stage(label,rows,bank):
        path=D/label
        path.mkdir()
        n=len(rows)
        dev=label=='discovery'
        if not dev:
            frozen=read(D/'selection.json')
            need(frozen==read(D/'discovery'/'frozen.json'),'not frozen')
        save(path/'questions.json',rows)
        pilot=p.PILOT/'discovery'
        stable=np.arange(n)%8<4
        if dev:
            prior=read(pilot/'questions.json')
            need(all((r==prior[i])==bool(stable[i]) for i,r in enumerate(rows)),'changed prompt')
        prefix_rows=[r for i,r in enumerate(rows) if not dev or not stable[i]]
        groups=[old.inputs(engine,prefix_rows[i:i+8]) for i in range(0,len(prefix_rows),8)]
        hs=[a for a,_,_,_ in groups]
        saved=[]
        def save_natural(layer_id,h):
            field=old.bits(t.cat([x[t.arange(8,device='cuda')[:,None],pos] for x,(_,m,r,pos) in zip(h,groups,strict=True)]))
            if dev and layer_id<=33:
                if layer_id%8==0:
                    with np.load(pilot/f'states_{layer_id:02d}.npz',allow_pickle=False) as raw:
                        history[:]=list(raw['states'][:,stable])
                full=np.empty((n,4,5120),dtype=np.uint16)
                full[stable]=history[layer_id%8]
                full[~stable]=field
                field=full
            saved.append(field)
            if len(saved)==8 or layer_id==40:
                offset=layer_id-len(saved)+1
                np.savez(path/f'states_{offset:02d}.npz',states=np.stack(saved))
                saved.clear()
        def run(layer,h):
            return [old.apply(layer,x,m,r) for x,(_,m,r,_) in zip(h,groups,strict=True)]
        history=[]
        save_natural(0,hs)
        for i in range(33):
            with engine.block(i) as layer:hs=run(layer,hs)
            save_natural(i+1,hs)
            if i%4==0:log(label+'_prefix',i+1,33)
        if dev:
            with np.load(pilot/'before_b33.npz',allow_pickle=False) as raw:full=raw['hidden']
            full[~stable]=old.bits(t.cat(hs))
            hs=list(bf(full).split(8))
            groups=[old.inputs(engine,rows[i:i+8]) for i in range(0,n,8)]
            del full
            history.clear()
        np.savez(path/'before_b33.npz',hidden=old.bits(t.cat(hs)))
        layers={i:bank.enter_context(engine.block(i)) for i in range(33,40)}
        def natural(i,h):
            grab=cap.Capture([r['case_id'] for r in rows],['base'],8,None)
            with grab.hooks(layers[i]):out=run(layers[i],h)
            save_natural(i+1,out)
            v=grab.finish()
            need(np.array_equal(old.bits(t.cat([a[:,-1] for a in out])),v['output'][0]),'state capture')
            np.savez(path/f'natural_b{i}.npz',**v)
            return out,v
        h34,v33=natural(33,hs)
        h35,v34=natural(34,h34)
        first=bf(v33['product'][0])
        z=bf(v34['product'][0])
        u=bf(v34['up'][0,:,9998])
        g=bf(v34['gate'][0,:,9998])
        def tail(arm,h,up,gate,product):
            last=[old.bits(t.cat([x[:,-1] for x in h]))]
            for i in range(35,40):
                h=run(layers[i],h)
                if arm=='base':save_natural(i+1,h)
                last.append(old.bits(t.cat([x[:,-1] for x in h])))
            out=readout(t.cat([x[:,-1] for x in h]))
            out.update(states=np.stack(last),up=old.bits(up),gate=old.bits(gate),product=old.bits(product))
            np.savez(path/(arm+'.npz'),**out)
            return out
        original=tail('base',h35,u,g,z[:,9998])
        if dev:
            with np.load(pilot/'base.npz',allow_pickle=False) as raw:
                for k,x in original.items():
                    ax=1 if k=='states' else 0
                    need(np.array_equal(np.compress(stable,x,axis=ax),np.compress(stable,raw[k],axis=ax)),'old pilot '+k)
            w=layers[34].mlp.up_proj.weight[9998].cpu().double().numpy()
            gamma=layers[34].post_attention_layernorm.weight.cpu().double().numpy()
            with np.load(src.D/'native.npz',allow_pickle=False) as f:
                need(np.array_equal(w,f['w']) and np.array_equal(gamma,f['gamma']),'row identity')
            scale=float(np.mean(1/np.sqrt(np.mean(metrics.f64(v34['post'][0])**2,axis=1)+1e-6)))
            W=layers[33].mlp.down_proj.weight.cpu().double().numpy()
            a33=(w*gamma*scale)@W
            n33=np.linalg.norm(W,axis=0)
            del W
            n34=np.linalg.norm(layers[34].mlp.down_proj.weight.cpu().double().numpy(),axis=0)
            np.savez(D/'weights.npz',w=w,gamma=gamma,a33=a33,n33=n33,n34=n34,scale=scale)
            frozen=metrics.selection(q,v33,v34,a33,n33,n34,original['scores'])
            freeze(path/'frozen.json',frozen)
            freeze(D/'selection.json',frozen)
        log(label+'_base',1,len(ARMS))
        means=bf(cap.to_bits(np.tile(np.array(frozen['u_mean']).reshape(-1),n//8)))
        donor=t.arange(n,device='cuda')^1
        need(all(rows[i^1]['noun']==r['noun'] and rows[i^1]['role']+r['role']==1 and
                 rows[i^1]['order']==r['order'] and rows[i^1]['form']==r['form'] for i,r in enumerate(rows)),'donor')
        def previous(ix):
            cursor=[0]
            def knock(mod,args):
                at=cursor[0]
                cursor[0]+=8
                z33=args[0].clone()
                need(t.equal(z33[:,-1],first[at:at+8]),'B33 baseline')
                z33[:,-1,ix]=0
                return (z33,)
            with layers[33].mlp.down_proj.register_forward_pre_hook(knock):alt=run(layers[33],hs)
            need(cursor[0]==n and all(t.equal(a[:,:-1],b[:,:-1]) for a,b in zip(alt,h34,strict=True)),'B33 leakage')
            return alt
        def change(h,arm,up,gate,column):
            cursor=[0]
            observed={'up':[],'gate':[],'z':[]}
            def swap(key,value):
                def replace(mod,args,out):
                    at=cursor[0]
                    if value is not None:
                        out=out.clone()
                        out[:,-1,9998]=value[at:at+8]
                    observed[key].append(out[:,-1,9998].clone())
                    return out
                return replace
            def write(mod,args):
                x=args[0]
                if column is not None:
                    x=x.clone()
                    if arm=='sham':
                        x[:,-1,column]=0
                        x[:,-1,column]=z[cursor[0]:cursor[0]+8,column]
                    else:x[:,-1,column]=0
                observed['z'].append(x[:,-1].clone())
                cursor[0]+=8
                return (x,)
            mlp=layers[34].mlp
            with ExitStack() as stack:
                stack.callback(mlp.up_proj.register_forward_hook(swap('up',up)).remove)
                stack.callback(mlp.act_fn.register_forward_hook(swap('gate',gate)).remove)
                stack.callback(mlp.down_proj.register_forward_pre_hook(write).remove)
                active=run(layers[34],h)
            need(cursor[0]==n and all(t.equal(a[:,:-1],b[:,:-1]) for a,b in zip(active,h35,strict=True)),'prefix')
            actual,gateout,out=[t.cat(observed[k]) for k in ('up','gate','z')]
            if h is h34:
                expected=z.clone()
                expected[:,9998]=(up if up is not None else u)*(gate if gate is not None else g)
                if column is not None and arm!='sham':expected[:,column]=0
                need(t.equal(out,expected),'down input')
            elif arm=='b33_rescue_u':
                need(t.equal(actual,u) and t.equal(out[:,9998],gateout*u),'restoration target')
            return tail(arm,active,actual,gateout,out[:,9998])
        target_h=None
        from_off=None
        for j,arm in enumerate(ARMS[1:],2):
            original_h=h34
            if arm=='b33_off':target_h=previous(frozen['target'])
            if arm in ('b33_off','b33_rescue_u'):original_h=target_h
            if arm.startswith('match'):original_h=previous(frozen['matched'][int(arm[-1])])
            up={'swap_u':u[donor],'swap_both':u[donor],'mean_u':means,'b33_rescue_u':u,'b33_only_u':from_off}.get(arm)
            gate=g[donor] if arm in ('swap_both','swap_g') else None
            col={'sham':9998,'off':9998,'off7339':7339,'off15287':15287}.get(arm)
            trial=change(original_h,arm,up,gate,col)
            if arm=='b33_off':from_off=bf(trial['up'])
            if arm=='sham':need(all(np.array_equal(original[k],trial[k]) for k in trial),'sham')
            log(label+'_'+arm,j,len(ARMS))
    with t.inference_mode():
        engine=old.Stream(q['snapshot'])
        for label,rows in [('discovery',q['cases'][:192]),('evaluation',q['cases'][192:])]:
            with ExitStack() as stack:stage(label,rows,stack)
            gc.collect()
            t.cuda.empty_cache()

def inventory():
    return {x.relative_to(D).as_posix():file_sha(x) for x in sorted(D.rglob('*')) if x.is_file() and x!=D/'index.json'}

def main(args):
    check_write(ROOT,(7 if args.action!='verify' else 1)*2**30)
    if args.action=='check':
        ROOT.mkdir(exist_ok=True)
        need(not PF.exists(),'existing check')
        pl=p.plan(p.questions())
        freeze(PLAN,pl)
        pf=p.Client(token_file=args.token_file).preflight(pl)
        save(PF,pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons'])&{'same_acquisition_key','same_analysis_key'}:print(m['run_id'],m['title'],m['reasons'])
        return
    q=review(args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            idx=dict(start=parent.now(),state='failed',scope=p.SCOPE,run_id=None)
            try:
                cuda(q)
                report,cases=metrics.score(q,D)
                save(D/'conclusion.json',report)
                src.write_csv(D/'cases.csv',cases)
                with (D/'case_results.jsonl').open('x',encoding='utf8') as f:
                    for r in cases:print(json.dumps(r,ensure_ascii=False),file=f)
                need(p.plan(q)==read(PLAN),'protocol drift')
                idx['state']='completed'
            except BaseException as e:
                idx['error']=traceback.format_exc()
                if isinstance(e,(TimeoutError,KeyboardInterrupt)):idx['state']='interrupted'
                raise
            finally:
                idx.update(end=parent.now(),files=inventory())
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==inventory(),'inventory')
    for name,rows in [('discovery',q['cases'][:192]),('evaluation',q['cases'][192:])]:
        need(read(D/name/'questions.json')==rows,'rows')
    report,cases=metrics.score(q,D)
    need(read(D/'conclusion.json')==report and [json.loads(s) for s in
         (D/'case_results.jsonl').read_text(encoding='utf8').splitlines()]==cases,'results readback')
    src.write_csv(D/'cases.csv',cases)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())

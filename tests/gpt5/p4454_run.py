"""One local P4454 CUDA experiment, exact source replay, no server registration/upload.
Check is preflight only. Verify uses stored files and CPU arithmetic.
"""
import argparse, json, time, traceback, shutil, sys
from contextlib import ExitStack, nullcontext
from p4454_contract import (os,np,cap,read,save,need,freeze,file_sha,digest,Client,check_write,Path,
    parent,BASE,OUT,PLAN,PF,DEST,ARMS,SCOPE,TARGET,RULE,CODE,questions,protocol,reviewed,choose,variants)
from p4454_metrics import metrics
from shared.dist_protocol.mechanism_trace import GpuLease


def inventory():
    return {f.name:file_sha(f) for f in sorted(DEST.iterdir()) if f.is_file() and f.name!='index.json'}


def baseline_identity(q,product,final,scores,raw):
    src=parent.SRC
    def combine(suffix,k):
        parts=[]
        for name in ('pilot','panel'):
            with np.load(src/(name+suffix),allow_pickle=False) as z: parts.append(z[k])
        return np.concatenate(parts,axis=1 if k=='states' else 0)
    need(np.array_equal(product[:248,q['design']['units']],combine('_native.npz','b34')),'old B34')
    need(np.array_equal(final[:248],combine('_states_40.npz','states')[0,:,-1]),'old B39 output')
    with np.load(src/'scores.npz',allow_pickle=False) as f:
        need(np.array_equal(scores[:248].view(np.uint32),f['scores'].view(np.uint32)),'old scores')
    with np.load(parent.RAW,allow_pickle=False) as f:
        need(np.array_equal(raw[:248],f['logits']),'P4453 token scores')
    pilot=[i for i,r in enumerate(q['cases'][:48]) if r['role']<2]
    from p4454_metrics import hue
    ans=hue(scores,q['design']['choices'])
    items=set()
    for name in range(4):
        for form in (0,1):
            ids=[i for i in pilot if q['cases'][i]['item']==name and q['cases'][i]['form']==form]
            if len(ids)==4 and all(q['cases'][i]['gold']==ans[i] for i in ids):items.add(name)
    need(sum(ans[i]>=0 for i in pilot)>=0.70*32 and len(items)>=2,'pilot gate')


def scored(q):
    with np.load(DEST/'natural_b34.npz',allow_pickle=False) as data:
        cap.verify(dict(data))
        bits=data['product'][0]
    with np.load(DEST/'natural_b39.npz',allow_pickle=False) as data:
        cap.verify(dict(data))
        last=data['output'][0]
    with np.load(DEST/'columns.npz',allow_pickle=False) as f:norm=f['norm']
    z=cap.as_float(bits)
    ctl=choose(z,norm,q['design']['units'],q['cases'])
    need(ctl==read(DEST/'controls.json'),'selected controls')
    modifications=variants(z,norm,q['design']['units'],q['cases'],ctl)
    scores,raw=[],[]
    original=None
    for arm in ARMS:
        with np.load(DEST/(arm+'.npz'),allow_pickle=False) as data:
            scores.append(data['scores'])
            raw.append(data['raw'])
            if arm=='base':
                original=data['states']
                need(np.array_equal(original[-1],last),'natural final')
                baseline_identity(q,bits,last,scores[0],raw[0])
            else:
                ids,values=modifications[arm]
                need(ids==data['ids'].tolist() and np.array_equal(values,data['changed']),'intervention')
                if arm=='sham':need(np.array_equal(data['states'],original),'sham field')
    score=np.stack(scores)
    return metrics(q,score,np.stack(raw),z,norm,ctl,modifications),score


def launch(q):
    os.environ.update(AI2050_TEST_WORK_DIR=str(DEST),CUDA_CACHE_DISABLE='1')
    import torch as t
    import psutil
    import p4440_order as old
    old.t=t
    t.manual_seed(4440)
    start=time.monotonic()
    proc=psutil.Process()
    need(t.cuda.is_available() and t.cuda.is_bf16_supported(),'CUDA')
    free=parent.ram()
    need(min(free)>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'free RAM, commit, or GPU')
    def log(stage,i,n):
        elapsed=time.monotonic()-start
        eta=f'{elapsed*(n-i)/i:.1f}s' if i else 'pending'
        used=t.cuda.memory_allocated()/2**20
        shared=old.shared()
        if shared is None:shared='unavailable'
        line=(f'{parent.now()} {stage} {i}/{n} elapsed={elapsed:.1f}s ETA={eta} '
              f'allocated_MiB={used:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
              f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={shared} '
              f'peak_host_MiB={proc.memory_info().peak_wset/2**20:.1f}')
        print(line,flush=True)
        with (DEST/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
        check_write(DEST,1024*2**20)
        if elapsed>=2700:raise TimeoutError('GPU budget')
        need(t.cuda.mem_get_info()[0]>2*2**30 and min(parent.ram())>2*2**30,'memory guard')
    old.log=log
    log('preparing',0,1)
    rows=q['cases']
    cfg=q['design']
    choices=cfg['choices']
    ids=[k for g in choices for k in g]
    save(DEST/'reproducibility.json',dict(scope=SCOPE,run_id=None,preflight=file_sha(PF),protocol=file_sha(PLAN),
         hardware=t.cuda.get_device_name(),runtime=parent.runtime_identity(),free_ram_commit=free,
         placement='CUDA BF16 SDPA, 8 x 64 left padding. Blocks 0..33 streamed once, 34..39 resident during arms. '
         'No KV. Only last valid prompt position modified. Batch order and source 48/200 readout boundaries preserved.',
         seed=4440,arms=ARMS,token_ids=ids,stage_limit_s=2700))
    def readout(engine,h):
        scores=[]
        raw=[]
        for begin,end in [(0,48),(48,248),(248,416)]:
            for i in range(begin,end,64):
                x=engine.logits(h[i:min(end,i+64)]).float()
                groups=t.stack([t.logsumexp(x[:,g],1) for g in choices],1)
                v,ix=x.topk(2,1)
                scores.append(t.cat([groups,ix,v,t.logsumexp(x,1,keepdim=True)],1).cpu().numpy())
                raw.append(x[:,ids].cpu().numpy())
        return np.concatenate(scores),np.concatenate(raw)

    def natural(hs):
        nonlocal stack_fields,offset
        cross=old.bits(t.cat([h[t.arange(8,device='cuda')[:,None],pos] for h,(_,m,rot,pos) in
                              zip(hs[31:],groups[31:],strict=True)]))
        stack_fields.append(cross)
        if len(stack_fields)==8 or offset+len(stack_fields)==41:
            np.savez(DEST/f'cross_states_{offset:02d}.npz',states=np.stack(stack_fields))
            offset+=len(stack_fields)
            stack_fields=[]

    stack_fields=[]
    offset=0
    with t.inference_mode(),ExitStack() as bank:
        engine=old.Stream(q['snapshot'])
        need(engine.cfg.model_type=='qwen3' and engine.H==40 and len(engine.layers)==40,'model')
        groups=[old.inputs(engine,rows[i:i+8]) for i in range(0,416,8)]
        hs=[g[0] for g in groups]
        natural(hs)
        for i in range(34):
            with engine.block(i) as layer:
                hs=[old.apply(layer,h,m,rot) for h,(_,m,rot,pos) in zip(hs,groups,strict=True)]
            natural(hs)
            if i%3==0 or i==33: log('prefix',i+1,34)
        with np.load(parent.SRC/'pilot_states_32.npz',allow_pickle=False) as f:
            need(np.array_equal(old.bits(t.cat([h[:,-1] for h in hs[:6]])),f['states'][2,:,-1]),'pilot prefix')
        np.savez(DEST/'before_b34.npz',hidden=old.bits(t.cat(hs)))
        layers={i:bank.enter_context(engine.block(i)) for i in range(34,40)}
        log('resident',0,len(ARMS))
        states=[]
        active=hs
        for i,layer in layers.items():
            capture=cap.Capture([r['case_id'] for r in rows],['natural'],8,None) if i in (34,39) else None
            with capture.hooks(layer) if capture is not None else nullcontext():
                active=[old.apply(layer,h,m,rot) for h,(_,m,rot,pos) in zip(active,groups,strict=True)]
            natural(active)
            states.append(old.bits(t.cat([h[:,-1] for h in active])))
            if capture is not None:
                values=capture.finish()
                need(np.array_equal(values['output'][0],states[-1]),'passive state')
                np.savez(DEST/f'natural_b{i}.npz',**values)
                if i==34:
                    product=values['product'][0]
                    prefix35=t.cat([x[:,:-1] for x in active])
        need(offset==41,'cross layer coverage')
        scores,raw=readout(engine,t.cat([h[:,-1] for h in active]))
        states=np.stack(states)
        np.savez(DEST/'base.npz',scores=scores,raw=raw,states=states)
        baseline_identity(q,product,states[-1],scores,raw)
        log('baseline_verified',1,len(ARMS))
        legacy=cfg['units']
        weight=layers[34].mlp.down_proj.weight
        norms=t.linalg.vector_norm(weight.double(),dim=0).cpu().numpy()
        z=cap.as_float(product)
        ctrl=choose(z,norms,legacy,rows)
        save(DEST/'controls.json',ctrl)
        columns=sorted(set(legacy+ctrl['matched']))
        np.savez(DEST/'columns.npz',norm=norms,ids=np.array(columns),down=old.bits(weight[:,columns]),
                 gamma=old.bits(engine.net.model.norm.weight),redwhite=old.bits(engine.net.lm_head.weight[[1151,5782]]))
        edits=variants(z,norms,legacy,rows,ctrl)
        reference=t.from_numpy(product).view(t.bfloat16).cuda()
        for arm_id,(name,(cols,changed)) in enumerate(edits.items(),2):
            y=t.from_numpy(changed).view(t.bfloat16).cuda()
            cursor=[0]
            seen=[]
            def intervene(mod,args):
                a=args[0]
                j=cursor[0]
                cursor[0]+=len(a)
                seen.append(a[:,-1].clone())
                out=a.clone()
                if name=='sham':out[:,-1,TARGET]=0
                out[:,-1,cols]=y[j:j+len(a)]
                return (out,)
            def confirm(mod,args):
                seen.append(args[0][:,-1].clone())
            steps=[]
            with ExitStack() as hooks:
                proj=layers[34].mlp.down_proj
                hooks.callback(proj.register_forward_pre_hook(intervene).remove)
                hooks.callback(proj.register_forward_pre_hook(confirm).remove)
                active=[old.apply(layers[34],h,m,rot) for h,(_,m,rot,pos) in zip(hs,groups,strict=True)]
            need(cursor[0]==416 and len(seen)==104 and t.equal(t.cat(seen[::2]),reference),'unchanged inputs')
            expected=reference.clone()
            expected[:,cols]=y
            need(t.equal(t.cat(seen[1::2]),expected) and
                 t.equal(t.cat([x[:,:-1] for x in active]),prefix35),'unexpected edit or prefix leakage')
            steps.append(old.bits(t.cat([x[:,-1] for x in active])))
            for i in range(35,40):
                active=[old.apply(layers[i],h,m,rot) for h,(_,m,rot,pos) in zip(active,groups,strict=True)]
                steps.append(old.bits(t.cat([x[:,-1] for x in active])))
            current,values=readout(engine,t.cat([x[:,-1] for x in active]))
            if name=='sham':
                need(np.array_equal(current,scores) and np.array_equal(raw,values)
                     and np.array_equal(steps,states),'sham mismatch')
            np.savez(DEST/(name+'.npz'),scores=current,raw=values,states=np.stack(steps),ids=np.array(cols),changed=changed)
            log(name,arm_id,len(ARMS))
    log('completed',len(ARMS),len(ARMS))


def lines(q,scores):
    arms=ARMS
    for i,r in enumerate(q['cases']):
        yield dict(case_id=r['case_id'],gold=r['gold'],arms={name:dict(top=int(v[11]),runner_up=int(v[12]),
                   margin=float(v[13])-float(v[14]),groups=v[:11].tolist()) for name,v in zip(arms,scores[:,i])})


def execute(q):
    need(not DEST.exists(),'prior attempt')
    with GpuLease():
        DEST.mkdir()
        idx=dict(start=parent.now(),scope=SCOPE,state='failed',run_id=None)
        try:
            save(DEST/'questions.json',q)
            need(file_sha(DEST/'questions.json')==digest(q),'question copy')
            for f in [*CODE,PLAN,PF]:shutil.copyfile(f,DEST/f.name)
            launch(q)
            report,scores=scored(q)
            save(DEST/'conclusion.json',report)
            with (DEST/'case_results.jsonl').open('x',encoding='utf8') as f:
                for line in lines(q,scores):print(json.dumps(line),file=f)
            need(protocol(q)==read(PLAN),'protocol changed')
            idx['state']='completed'
            print(report['primary'],report['calibration'],flush=True)
        except BaseException as err:
            if isinstance(err,(KeyboardInterrupt,TimeoutError)):idx['state']='interrupted'
            save(DEST/'error.json',dict(trace=traceback.format_exc()))
            raise
        finally:
            idx.update(end=parent.now(),files=inventory())
            save(DEST/'index.json',idx)


def verify(q):
    idx=read(DEST/'index.json')
    need(idx['state']=='completed' and idx['files']==inventory(),'inventory')
    report,scores=scored(q)
    need(report==read(DEST/'conclusion.json') and
         list(lines(q,scores))==[json.loads(line) for line in (DEST/'case_results.jsonl').read_text(encoding='utf8').splitlines()],
         'readback')
    print('verified',file_sha(DEST/'index.json'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['check','local','verify'])
    ap.add_argument('--token-file',type=Path)
    ap.add_argument('--preflight-id')
    args=ap.parse_args()
    check_write(OUT,4*2**30)
    if args.action=='check':
        q=questions()
        p=protocol(q)
        OUT.mkdir(exist_ok=True)
        need(not PF.exists(),'existing check')
        freeze(PLAN,p)
        pf=Client(token_file=args.token_file).preflight(p)
        save(PF,pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons']) & {'same_acquisition_key','same_analysis_key'}:
                print(m['run_id'],m['title'],m['reasons'])
    elif args.action=='local':
        execute(reviewed(args.preflight_id))
    else:
        verify(reviewed(read(PF)['preflight_id']))

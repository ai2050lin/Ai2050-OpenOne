"""RMS-matched follow-up to P4454. Only original blocks 34..39 on exact saved inputs."""
import argparse,json,time,traceback
from contextlib import ExitStack
import p4454_contract as c
from p4454_contract import (parent,np,cap,read,save,need,file_sha,freeze,check_write,Client,Path,digest,os,validate_plan)
from p4454_follow_contract import ROOT,DEST,PF,PLAN,NAMES,design,prescriptions,ALL,INDEX
from p4454_metrics import hue
from shared.dist_protocol.mechanism_trace import GpuLease


def check_source(receipt):
    import p4454_run as old
    p=design()
    pf=read(PF)
    need(p==read(PLAN) and digest(p)==pf['plan_sha256'] and pf['preflight_id']==receipt and
         validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'preflight')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('running','completed')
                 for m in pf['matches']),'duplicate')
    need(read(c.DEST/'index.json')['files']==old.inventory(),'prior data')
    return c.reviewed(read(c.PF)['preflight_id'])


def replay(q):
    os.environ['AI2050_TEST_WORK_DIR']=str(DEST)
    import torch as t
    import psutil
    import p4440_order as old
    old.t=t
    start=time.monotonic()
    def log(stage,i,n):
        elapsed=time.monotonic()-start
        eta=elapsed*(n-i)/i if i else None
        msg=(f'{parent.now()} {stage} {i}/{n} elapsed={elapsed:.2f}s ETA={eta} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} '
             f'peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (DEST/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        check_write(DEST,512*2**20)
        if elapsed>=1200:raise TimeoutError('GPU budget')
        need(min(parent.ram())>2*2**30 and t.cuda.mem_get_info()[0]>2*2**30,'memory guard')
    old.log=log
    need(t.cuda.is_available() and t.cuda.is_bf16_supported() and t.cuda.mem_get_info()[0]>=12*2**30 and
         min(parent.ram())>=9*2**30,'resource gate')
    log('prepare',0,1)
    bits,gate,up,edits,donor,ratio=prescriptions(q)
    save(DEST/'reproducibility.json',dict(runtime=parent.runtime_identity(),source=INDEX,plan=file_sha(PLAN),
         preflight=file_sha(PF),gpu=t.cuda.get_device_name(),ratios=ratio,units=list(ALL),donor=donor,
         placement='Original CUDA BF16 h34 and blocks34..39, fixed left padding and original RoPE. No KV.',scope=c.SCOPE))
    def bf(x):
        return t.from_numpy(np.ascontiguousarray(x)).view(t.bfloat16).cuda()
    t.manual_seed(4440)
    with t.inference_mode(),ExitStack() as stack:
        before=bf(bits)
        g,u=bf(gate),bf(up)
        with np.load(c.DEST/'before_b34.npz',allow_pickle=False) as f:prefix=bf(f['hidden'])
        engine=old.Stream(q['snapshot'])
        cases=q['cases']
        groups=[old.inputs(engine,cases[i:i+8])[1:3] for i in range(0,len(cases),8)]
        layers=[stack.enter_context(engine.block(i)) for i in range(34,40)]
        controls=layers[0].mlp
        choices=q['design']['choices']
        ids=[i for a in choices for i in a]
        log('blocks',0,len(NAMES))
        for j,name in enumerate(NAMES):
            expected=before.clone()
            expected[:,list(ALL)]=bf(edits[name])
            recorded=[]
            def change_gate(mod,args,result):
                out=result.clone()
                out[:,-1,9998]=g[offset:offset+8]
                return out
            def change_up(mod,args,result):
                out=result.clone()
                out[:,-1,9998]=u[offset:offset+8]
                return out
            def block_columns(mod,args):
                out=args[0].clone()
                out[:,-1,list(ALL)]=expected[offset:offset+8,list(ALL)]
                return (out,)
            def observe(mod,args):
                recorded.append(args[0][:,-1].clone())
            hs=[]
            with ExitStack() as hooks:
                if name in ('gate','both'):hooks.callback(controls.act_fn.register_forward_hook(change_gate).remove)
                if name in ('up','both'):hooks.callback(controls.up_proj.register_forward_hook(change_up).remove)
                if name not in ('base','gate','up','both'):
                    hooks.callback(controls.down_proj.register_forward_pre_hook(block_columns).remove)
                hooks.callback(controls.down_proj.register_forward_pre_hook(observe).remove)
                for k,(mask,rot) in enumerate(groups):
                    offset=k*8
                    hs.append(old.apply(layers[0],prefix[offset:offset+8],mask,rot))
            need(t.equal(t.cat(recorded),expected),'product replay '+name)
            if j==0:prior=t.cat([h[:,:-1] for h in hs])
            else:need(t.equal(t.cat([h[:,:-1] for h in hs]),prior),'prefix spill')
            states=[old.bits(t.cat([h[:,-1] for h in hs]))]
            for layer in layers[1:]:
                hs=[old.apply(layer,h,m,rot) for h,(m,rot) in zip(hs,groups,strict=True)]
                states.append(old.bits(t.cat([h[:,-1] for h in hs])))
            x=t.cat([h[:,-1] for h in hs])
            scores=[]
            raw=[]
            for a,b in [(0,48),(48,248),(248,416)]:
                for i in range(a,b,64):
                    logits=engine.logits(x[i:min(i+64,b)]).float()
                    z=t.stack([t.logsumexp(logits[:,group],1) for group in choices],1)
                    v,ix=logits.topk(2,1)
                    scores.append(t.cat([z,ix,v,t.logsumexp(logits,1,keepdim=True)],1).cpu().numpy())
                    raw.append(logits[:,ids].cpu().numpy())
            fields=dict(states=np.stack(states),scores=np.concatenate(scores),raw=np.concatenate(raw))
            np.savez(DEST/(name+'.npz'),**fields)
            if j<=1:
                with np.load(c.DEST/('base.npz' if not j else 'off.npz'),allow_pickle=False) as ref:
                    need(all(np.array_equal(ref[k],v) for k,v in fields.items()),'different replay')
            log(name,j+1,len(NAMES))


def evaluate(q):
    records=q['cases']
    chosen=q['design']['choices']
    ids=[i for a in chosen for i in a]
    score,raw={},{}
    for name in NAMES:
        with np.load(DEST/(name+'.npz'),allow_pickle=False) as data:
            score[name]=data['scores']
            raw[name]=data['raw'].astype(float)
            if name in ('base','repeat_off'):
                with np.load(c.DEST/('base.npz' if name=='base' else 'off.npz'),allow_pickle=False) as ref:
                    need(all(np.array_equal(data[k],ref[k]) for k in ('states','scores','raw')),'source mismatch')
    gap={k:v[:,ids.index(1151)]-v[:,ids.index(5782)] for k,v in raw.items()}
    a=read(c.DEST/'conclusion.json')
    results={}
    for key,record in a['cases'].items():
        i,j,l,r=record['rows']
        y={k:float(v[i]-v[j]-v[l]+v[r]) for k,v in gap.items()}
        need((y['base'],y['repeat_off'])==(record['I']['base'],record['I']['off']),'reference I')
        sign=np.sign(y['base']).item()
        loss=sign*(y['base']-y['repeat_off'])
        gain=sign*(y['keep9998']-y['drop3'])
        other=max(abs(y[k]-y['base']) for k in ('off7339','off15287'))
        alt=max(abs(y[k]-y['drop3']) for k in ('keep7339','keep15287'))
        results[key]=dict(I=y,primary=record['primary'],matched=loss>other+.25,other=other,
            recovered=gain,comparison=alt,rescue=gain>alt+.25 and gain>=loss*.5,
            interaction=y['both']-y['gate']-y['up']+y['base'])
    predicted={k:hue(a,chosen) for k,a in score.items()}
    gold=np.asarray([r['gold'] for r in records])
    stats={}
    for f in range(2):
        for t in range(2):
            sel=[i for i,r in enumerate(records) if r['form']==f and r.get('role_form',r['form'])==t and gold[i]>=0]
            need(len(sel)==80,'coverage')
            sec={}
            for k in NAMES:
                ok=predicted[k][sel]==gold[sel]
                was=predicted['base'][sel]==gold[sel]
                sec[k]=dict(correct=int(ok.sum()),lost=int((was&~ok).sum()),gained=int((ok&~was).sum()),
                           rms_to_both=float(np.mean((gap[k][sel]-gap['both'][sel])**2)**.5))
            stats[str(f)+str(t)]=sec
    guard=[i for i,r in enumerate(records) if r['gold']<0]
    for arm in ['gate','up','both']:
        need(np.array_equal(score[arm][guard],score['base'][guard]) and
             np.array_equal(raw[arm][guard],raw['base'][guard]),'identity-donor drift')
    table=[dict(case_id=r['case_id'],answers={k:dict(top=int(score[k][i,11]),hue=int(predicted[k][i]),
               red_minus_white=float(gap[k][i])) for k in NAMES}) for i,r in enumerate(records)]
    return dict(conditions=results,stats=stats,scope=c.SCOPE,guards=len(guard),
           rms_to_both={k:float(np.mean((v[gold>=0]-gap['both'][gold>=0])**2)**.5) for k,v in gap.items()}), table


def inventory():
    return {p.name:file_sha(p) for p in sorted(DEST.iterdir()) if p.name!='index.json'}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['check','local','verify'])
    ap.add_argument('--token-file',type=Path)
    ap.add_argument('--preflight-id')
    args=ap.parse_args()
    check_write(ROOT,2**30)
    if args.action=='check':
        ROOT.mkdir(exist_ok=True)
        need(not PF.exists(),'duplicate')
        p=design()
        freeze(PLAN,p)
        pf=Client(token_file=args.token_file).preflight(p)
        save(PF,pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons']) & {'same_acquisition_key','same_analysis_key'}:print(m['run_id'],m['title'],m['reasons'])
        return
    q=check_source(args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    if args.action=='local':
        need(not DEST.exists(),'existing attempt')
        with GpuLease():
            DEST.mkdir()
            idx=dict(state='failed',started=parent.now(),run_id=None,scope=c.SCOPE)
            try:
                replay(q)
                rep,rows=evaluate(q)
                save(DEST/'conclusion.json',rep)
                with (DEST/'case_results.jsonl').open('x',encoding='utf8') as f:
                    for r in rows:print(json.dumps(r),file=f)
                need(design()==read(PLAN),'version drift')
                idx['state']='completed'
            except BaseException as exc:
                idx.update(error=traceback.format_exc())
                if isinstance(exc,(TimeoutError,KeyboardInterrupt)):idx['state']='interrupted'
                raise
            finally:
                idx.update(ended=parent.now(),files=inventory())
                save(DEST/'index.json',idx)
    idx=read(DEST/'index.json')
    need(idx['files']==inventory() and idx['state']=='completed','supplement identity')
    rep,rows=evaluate(q)
    need(rep==read(DEST/'conclusion.json') and rows==[json.loads(x) for x in
         (DEST/'case_results.jsonl').read_text(encoding='utf8').splitlines()],'result drift')
    print('verified',file_sha(DEST/'index.json'))


if __name__=='__main__':main()

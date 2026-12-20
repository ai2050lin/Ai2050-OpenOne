"""P4455 exploration. Audit natural amplitude on discovery, matched controls on existing evaluation prefixes."""
import time,os,json,traceback
from contextlib import ExitStack
import p4455_run as runner
from p4455_run import (p,c,src,metrics,D,cap,parent,read,save,file_sha,check_write,need,freeze,np,digest,
                        validate_plan,runtime_identity,GpuLease)
from pathlib import Path
OUT=p.ROOT/'matched'
HERE=OUT/'local'
PLAN=OUT/'plan.json'
PF=OUT/'preflight.json'
SUB=D/'evaluation'
ARMS=['base','off','natural','norm0','norm1','norm2','norm3']
RULE=('Follow-up triggered by failed legacy calibration on new discovery names. This does not override either frozen decision. '
      'Select without evaluation outcomes. Recheck B34 energy E=RMS(z)*norm(Wcolumn) on all 192 discovery prompts. '
      'Only 15391 should be within [0.8,1.25] besides 9998. Natural KO plus four amplitude-controlled perturbations on '
      'other columns with closest log E, including 15391, 7339, 13201 and 13449. Subtract z9998*norm(w9998)/norm(wj) from z_j. '
      'Use same inputs for all, no answer-conditioned intervention. Reuse evaluation B33 full prefix only; require identical '
      'base and off states B34..39, scores and 48 raw logits, unchanged earlier positions, and all unaffected products. '
      'Report achieved amplitude ratios, strict-loss rates and equal-name loss differences per role and both forms. '
      'Require all norm perturbations within [0.98,1.02] pooled and natural control in range on evaluation. '
      'For each role require 9998 white loss at least .10 over max control and differential loss over other colours '
      'at least .10 larger than maximum control differential, plus original non-calibration gates. Describe only. '
      'Single Qwen3-14B CUDA BF16 1200s, 3 GiB disk, 12 GiB free GPU, 9 GiB free physical and commit. No archive.')
def choose():
    with np.load(D/'weights.npz',allow_pickle=False) as w,np.load(D/'discovery/natural_b34.npz',allow_pickle=False) as f:
        norms=w['n34']
        mag=(metrics.f64(f['product'][0])**2).mean(0)**.5*norms
    ratio=mag/mag[9998]
    found=[int(i) for i in np.flatnonzero((ratio>=.8)&(ratio<=1.25)) if i!=9998]
    order=sorted((i for i in range(len(mag)) if i!=9998 and mag[i]>0),key=lambda i:(abs(np.log(ratio[i])),i))[:4]
    need(found==[15391] and order==[15391,7339,13201,13449],'discovery controls')
    return order,norms,ratio[order].tolist()

def plan(q):
    pl=p.plan(q)
    need(pl==read(p.PLAN) and file_sha(D/'selection.json')=='0dc14233c3e3ad212dafa97050dc782f14c74143d31689bdca8cde07af36a050'
         and read(D/'index.json')['state']=='completed','original identity')
    files={f.name:file_sha(f) for f in [*p.SCRIPTS,Path(__file__).resolve()]}
    order,_,rel=choose()
    pl.update(title='P4455 以发现组重新匹配第 9998 号单元的自然与同幅对照',
        hypothesis='在白色首词上 9998 单关的损失与损失差均超过每一个自然和同幅对照。',criteria=RULE,
        principle='冻结发现组幅度最接近的单元。只重用新验证组存档前缀，校验相同基线并比较同层关闭与逐题同幅扰动。',
        alternatives='普遍敏感、单元幅度或列方向。仅探索性结果。',
        analysis=dict(method_version='p4455-amplitude-audit-v1',code_sha256=digest(files),scoring_sha256=digest(RULE),
           selection=dict(scripts=files,original=file_sha(D/'index.json'),order=order,relative=rel),
           required_artifact_roles=['native_field','case_results']))
    cases=q['cases'][192:]
    qs=dict(q,cases=cases)
    pl['dataset'].update(id='p4455-evaluation-amplitude',content_sha256=digest(qs),questions_file_sha256=digest(qs),
              case_count=len(cases),split_manifest_sha256=digest([r['case_id'] for r in cases]),exposure='Same evaluation panel as P4455. Exploratory only.')
    pl['acquisition'].update(code_sha256=digest(files),entrypoint_sha256=file_sha(Path(__file__).resolve()),
        inputs_sha256=digest([r['ids'] for r in cases]),questions_file_sha256=digest(qs),
        capture=dict(layers=list(range(33,41)),targets=['B34/U'+str(i) for i in [9998,*order]],readouts=['answer'],
             boundary='Saved full B33 input, last-answer B34 down projection input, all other products held.',arms=ARMS,batch=8,pad=64))
    validate_plan(pl)
    return pl

def edits():
    order,norms,_=choose()
    with np.load(SUB/'natural_b34.npz',allow_pickle=False) as f:raw=f['product'][0]
    x=metrics.f64(raw)
    target=x[:,9998]
    work={'base':(9998,raw[:,9998]),'off':(9998,np.zeros(len(x),dtype=np.uint16)),
          'natural':(order[0],np.zeros(len(x),dtype=np.uint16))}
    for j,i in enumerate(order):
        work['norm'+str(j)]=(i,cap.to_bits(x[:,i]-target*norms[9998]/norms[i]))
    return raw,work,{k:float(np.linalg.norm(metrics.f64(b)-x[:,i])*norms[i]/(np.linalg.norm(target)*norms[9998]))
                     for k,(i,b) in work.items()}

def cuda(q):
    os.environ['AI2050_TEST_WORK_DIR']=str(HERE)
    import torch as t
    import psutil
    import p4440_order as old
    old.t=t
    t.manual_seed(4440)
    start=time.monotonic()
    def log(step,i,n):
        sec=time.monotonic()-start
        eta=round(sec*(n-i)/i,2) if i else None
        msg=(f'{parent.now()} {step} {i}/{n} elapsed_s={sec:.2f} ETA_s={eta} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} '
             f'peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (HERE/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        check_write(HERE,1024**3)
        if sec>1200:raise TimeoutError('time cap')
        need(min(parent.ram())>2*2**30 and t.cuda.mem_get_info()[0]>2*2**30,'memory')
    old.log=log
    need(t.cuda.is_available() and t.cuda.is_bf16_supported() and t.cuda.mem_get_info()[0]>12*2**30
         and min(parent.ram())>=9*2**30,'memory gate')
    log('prepare',0,1)
    rows=q['cases'][192:]
    need(rows==read(SUB/'questions.json'),'cases')
    save(HERE/'runtime.json',dict(inputs=file_sha(SUB/'questions.json'),snapshot=q['snapshot'],plan=file_sha(PLAN),
         preflight=file_sha(PF),machine=t.cuda.get_device_name(),runtime=runtime_identity(),source=file_sha(D/'index.json')))
    def bf(v):return t.from_numpy(np.ascontiguousarray(v)).view(t.bfloat16).cuda()
    raw,work,_=edits()
    choices=q['design']['choices']
    ids=sum(choices,[])
    with t.inference_mode(),ExitStack() as stack:
        engine=old.Stream(q['snapshot'])
        layers=[stack.enter_context(engine.block(i)) for i in range(33,40)]
        groups=[old.inputs(engine,rows[i:i+8])[1:3] for i in range(0,len(rows),8)]
        with np.load(SUB/'before_b33.npz',allow_pickle=False) as f:before=bf(f['hidden'])
        def run(layer,h):
            return [old.apply(layer,x,m,r) for x,(m,r) in zip(h,groups,strict=True)]
        hs=run(layers[0],before.split(8))
        del before
        z=bf(raw)
        log('restored',0,len(ARMS))
        for j,k in enumerate(ARMS,1):
            unit,val=work[k]
            expected=z.clone()
            expected[:,unit]=bf(val)
            pos=[0]
            def change(mod,args):
                cursor=pos[0]
                pos[0]+=8
                need(t.equal(args[0][:,-1],z[cursor:cursor+8]),'base product')
                out=args[0].clone()
                out[:,-1,unit]=expected[cursor:cursor+8,unit]
                need(t.equal(out[:,-1],expected[cursor:cursor+8]),'modified products')
                return (out,)
            with layers[1].mlp.down_proj.register_forward_pre_hook(change):
                h=run(layers[1],hs)
            if j==1:prior=t.cat([x[:,:-1] for x in h])
            need(pos[0]==len(rows) and t.equal(t.cat([x[:,:-1] for x in h]),prior),'position')
            states=[old.bits(t.cat([x[:,-1] for x in h]))]
            for layer in layers[2:]:
                h=run(layer,h)
                states.append(old.bits(t.cat([x[:,-1] for x in h])))
            scores=[]
            rawlog=[]
            for b in t.cat([x[:,-1] for x in h]).split(64):
                a=engine.logits(b).float()
                groupscores=t.stack([t.logsumexp(a[:,g],1) for g in choices],1)
                v,ix=a.topk(2,1)
                scores.append(t.cat([groupscores,ix,v,t.logsumexp(a,1,keepdim=True)],1).cpu().numpy())
                rawlog.append(a[:,ids].cpu().numpy())
            fields=dict(states=np.stack(states),scores=np.concatenate(scores),raw=np.concatenate(rawlog))
            if j<=2:
                with np.load(SUB/(k+'.npz'),allow_pickle=False) as f:
                    need(all(np.array_equal(f[name],v) for name,v in fields.items()),'prefix mismatch')
            else:np.savez(HERE/(k+'.npz'),**fields,unit=unit,changed=val)
            log(k,j,len(ARMS))

def evaluate(q):
    h,top,m={},{},{}
    rows=q['cases'][192:]
    _,work,ratios=edits()
    for k in ARMS:
        path=SUB if k in ['base','off'] else HERE
        with np.load(path/(k+'.npz'),allow_pickle=False) as f:
            v=f['scores']
            if path==HERE:
                need(int(f['unit'])==work[k][0] and np.array_equal(f['changed'],work[k][1]),'intervention')
            h[k]=metrics.color(v,q)
            top[k]=np.where(v[:,13]>v[:,14],v[:,11],-1).astype(int)
            m[k]=metrics.margin(f['raw'].astype(float),q)
    fit=.8<=ratios['natural']<=1.25 and all(.98<=ratios[k]<=1.02 for k in ARMS[3:])
    old=read(D/'conclusion.json')
    result=dict(scope=RULE,amplitude=ratios,calibrated=fit,roles={})
    for r in range(2):
        sub={}
        for j in ['all','0','1']:
            ix=np.array([row['role']==r and (j=='all' or int(j)==row['form']) for row in rows])
            data={}
            for k in ARMS:
                d={}
                for col in ['white','other']:
                    mask=ix&(h['base']>=0)&((h['base']==q['design']['colors'].index('white'))==(col=='white'))
                    loss=mask&(h['base']!=h[k])
                    den=mask.reshape(-1,8).sum(1)
                    num=loss.reshape(-1,8).sum(1)
                    d[col]=dict(names=int(sum(den>0)),n=int(mask.sum()),lost=int(loss.sum()),
                          rate=float((num[den>0]/den[den>0]).mean()) if den.any() else None,
                          flips=int((loss&(h[k]>=0)).sum()))
                w=d['white']['rate']
                b=d['other']['rate']
                d['difference']=w-b if None not in (w,b) else None
                data[k]=d
            sub[j]=data
        v=sub['all']
        s=old['strict'][str(r)]
        if v['off']['difference'] is not None:
            ref=s['details']['-1']['difference']
            need(abs(v['off']['difference']-ref)<1e-10,'baseline')
            excess=v['off']['white']['rate']-max(v[k]['white']['rate'] for k in ARMS[2:])
            dif=v['off']['difference']-max(v[k]['difference'] for k in ARMS[2:])
            passed=fit and min(old['frame_hue'])>=.50 and min(excess,dif)>=.1 and all(b for k,b in s['status'].items() if k!='calibrated')
        else:excess=dif=None;passed=False
        result['roles'][str(r)]=dict(arms=sub,excess=excess,excess_difference=dif,passed=passed)
    details=[dict(case_id=r['case_id'],noun=r['noun'],part=r['phrase'],
        **{k:(q['design']['colors'][h[k][i]] if h[k][i]>=0 else 'tie' if top[k][i]<0 else 'noncolour') for k in ARMS},
        **{k+'_M':m[k][i] for k in ARMS}) for i,r in enumerate(rows)]
    return result,details

def main(args):
    check_write(OUT,3*2**30)
    q=runner.review(read(p.PF)['preflight_id'])
    need(read(D/'index.json')['files']==runner.inventory() and file_sha(D/'index.json')=='b54250950e9b470fc942403870bb8c0d1a599af6408832e1bc89bb13359a47cd','primary')
    pl=plan(q)
    if args.action=='check':
        OUT.mkdir(exist_ok=True)
        need(not PF.exists(),'existing receipt')
        freeze(PLAN,pl)
        pf=p.Client(token_file=args.token_file).preflight(pl)
        save(PF,pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons'])&{'same_acquisition_key','same_analysis_key'}:print(m['run_id'],m['title'],m['reasons'])
        return
    pf=read(PF)
    need(pl==read(PLAN) and digest(pl)==pf['plan_sha256'] and validate_plan(pl)==(pf['acquisition_key'],pf['analysis_key']),'identity')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running') for m in pf['matches']),'duplicate')
    if args.action=='local':
        need(args.preflight_id==pf['preflight_id'],'receipt')
        with GpuLease():
            HERE.mkdir()
            idx=dict(start=parent.now(),state='failed',run_id=None,scope=p.SCOPE)
            try:
                cuda(q)
                rep,rows=evaluate(q)
                save(HERE/'conclusion.json',rep)
                src.write_csv(HERE/'cases.csv',rows)
                with (HERE/'case_results.jsonl').open('x',encoding='utf8') as f:
                    for r in rows:print(json.dumps(r),file=f)
                need(plan(q)==pl,'code drift')
                idx['state']='completed'
            except BaseException as exc:
                idx['error']=traceback.format_exc()
                if isinstance(exc,(TimeoutError,KeyboardInterrupt)):idx['state']='interrupted'
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(HERE))
                save(HERE/'index.json',idx)
    idx=read(HERE/'index.json')
    need(idx['state']=='completed' and src.inventory(HERE)==idx['files'],'hashes')
    rep,rows=evaluate(q)
    need(rep==read(HERE/'conclusion.json') and rows==[json.loads(s) for s in
        (HERE/'case_results.jsonl').read_text().splitlines()],'results')
    src.write_csv(HERE/'cases.csv',rows)
    print('verified',file_sha(HERE/'index.json'))

if __name__=='__main__':main(src.arguments())

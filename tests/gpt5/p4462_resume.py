"""Resume only final readout at the existing B39 checkpoint. Retain original decisions and exact replay."""
import os,traceback,time
import p4462_path as w
from p4462_path import (np,Path,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
  f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,NINE,HERE,a,WHITE,c,e,ARMS,CLAMP)
ROOT=e.ROOT.parent/'readout'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='ba164bb4959cb06d6a74e00f2b1048d901912935bd58cc0e930b891074db4355'
RULE=w.RULE+(' Readout-only recovery. All natural states already matched through hs40. Original attempt failed '
 'exact scores before saving logits. Require exact full natural readout in original 1600 ordering, '
 'and exact selected natural readout. Use native batches of 64 through top-2 and logsumexp, '
 'discard padded rows only after full reductions. Reconstruct trimmed-batch diagnostic separately. '
 'If consecutive 64 selected grouping fails, place selected rows at original batch slots and fill rest '
 'with natural rows; use same arrangement for every arm. If both fail stop. No layer repeated.')

def design():
    p,q,sel=w.design()
    idx=read(w.D/'index.json')
    need(file_sha(w.D/'index.json')==REF and idx['state']=='failed' and 'ValueError: replay scores' in idx['error']
        and p==read(w.PLAN) and q==read(w.D/'questions.json') and sel==read(w.D/'split.json'),'interrupted')
    scripts=p['analysis']['selection']['scripts'].copy()
    scripts[Path(__file__).name]=file_sha(Path(__file__))
    p.update(title=p['title']+'（从 hs40 续算读出）',criteria=RULE)
    p['analysis'].update(method_version='p4462-output-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE))
    p['analysis']['selection'].update(scripts=scripts,stopped=REF)
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name])
    p['acquisition']['capture'].update(layers=[40],restart=REF)
    validate_plan(p)
    return p,q,sel

def verify_data():
    e.verify_data()
    host.reviewed(read(w.PLAN),w.ROOT,read(w.PF)['preflight_id'])
    for mod in (e,w):need(src.inventory(mod.D)==read(mod.D/'index.json')['files'],'data')
    with np.load(w.D/'hs40.npz') as f:
        need(np.array_equal(f['base'],natural('states')[read(w.D/'split.json')['indices']]),'state')

def natural(k):
    rows=[]
    for _,path,_ in PANELS:
        with np.load(path/'base.npz') as f:
            rows.append(f[k][-1] if k=='states' else f[k])
    return np.concatenate(rows)

class Fields:
    def __truediv__(self,k):
        return (w.D if k in ('questions.json','split.json','native.npz') else D)/k

def evaluate(q,sel,first):
    import p4462_effect as ef
    prev=ef.D
    ef.D=Fields()
    try:host.write(D,*ef.score(q,sel),first=first)
    finally:ef.D=prev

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
    ix=np.array(sel['indices'])
    order0=np.arange(count)
    selected=order0.reshape(-1,64) if count%64==0 else np.resize(order0,((count+63)//64,64))
    slots=[np.flatnonzero(ix%64==i) for i in range(64)]
    aligned=np.full((max(map(len,slots)),64),-1,int)
    for i,indices in enumerate(slots):aligned[:len(indices),i]=indices
    def readout(bits,batches,trim=False):
        x=t.from_numpy(bits).view(t.bfloat16).cuda()
        raw=np.zeros((len(x),48),np.float32)
        scores=np.zeros((len(x),16),np.float32)
        for j,order in enumerate(batches):
            logits=net.logits(x[t.tensor(np.where(order<0,0,order),device='cuda')]).float()
            mask=order>=0
            if trim and j==len(batches)-1:
                n=len(x)-64*j
                order=order[:n]
                mask=mask[:n]
                logits=logits[:n]
            values,tokens=logits.topk(2,1)
            cls=t.stack([t.logsumexp(logits[:,z],1) for z in choices],1)
            scores[order[mask]]=t.cat([cls,tokens,values,t.logsumexp(logits,1,keepdim=True)],1).cpu().numpy()[mask]
            raw[order[mask]]=logits[:,ids].cpu().numpy()[mask]
        return dict(scores=scores,raw=raw)
    def compare(out,target):
        d={}
        for k,u in out.items():
            v=target[k]
            need(np.isfinite(u).all() and u.shape==v.shape,'shape')
            bad=u!=v
            d[k]=dict(mismatch=int(bad.sum()),columns=np.where(bad.any(0))[0].tolist(),
                rows=np.where(bad.any(1))[0].tolist(),max_error=float(abs(u-v).max()))
        return d
    def clean(d):return not any(x['mismatch'] for x in d.values())
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        ref={k:natural(k) for k in ['raw','scores']}
        res=dict(original=compare(readout(natural('states'),np.arange(1600).reshape(-1,64)),ref))
        target={k:v[ix] for k,v in ref.items()}
        with np.load(w.D/'hs40.npz') as f:
            base=f['base']
        res['trim']=compare(readout(base,selected,True),target)
        selected=selected.copy()
        selected.ravel()[count:]=-1
        out=readout(base,selected)
        res['full64']=compare(out,target)
        if not clean(res['full64']):
            selected=aligned
            out=readout(base,selected)
            res['slots']=compare(out,target)
        save(D/'readout_checks.json',res)
        need(clean(res['original']) and clean(compare(out,target)) and
             np.array_equal(np.sort(selected[selected>=0]),order0),'exact replay')
        np.savez(D/'base_logits.npz',**out)
        np.savez(D/'layout.npz',batches=selected)
        codes=ARMS[1:]+[k+str(i) for k in CLAMP for i in range(35,40)]
        for i,key in enumerate(codes,1):
            with np.load(w.D/('hs40.npz' if key in ARMS else 'clamped.npz')) as f:
                out=readout(f[key],selected)
            np.savez(D/(key+'_logits.npz'),**out)
            if i%3==1 or i==len(codes):log(key,i,len(codes))

def main(args):
    check_write(ROOT,2*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_data()
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                run(q,sel)
                evaluate(q,sel,True)
                need(design()[0]==p,'drift')
                idx['state']='completed'
            except BaseException:
                idx.update(error=traceback.format_exc())
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'artifacts')
    if args.action=='verify':evaluate(q,sel,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())

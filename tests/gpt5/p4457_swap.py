"""Cross two frozen new prompt bodies with both original endings; reuse observed diagonal."""
import traceback,gc,re
import p4457_transfer2 as prior
import p4457_transfer2_score as score
from p4457_transfer2 import (ROOT as ORIGINAL, Tokenizer, addr, b,bird,src,host,Path,BASE,read,save,
    need,prev,file_sha,np,cap,f64,margin,rms,color,check_write,digest,runtime_identity,parent,
    validate_plan,GpuLease,ARMS)
ROOT=ORIGINAL.parent/'swap'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='4a4e98e357157ec4d3a5964f15bcecf042e8e545506f6ce8e1022bed96a8f2a1'
TAIL=['\nThe answer is "','\nColor: "']
RULE=('Post hoc identification after P4457 transfer failure. Fill two missing cells of the exact 2 by 2 '
      'new prompt body by answer suffix design, reuse existing diagonal. Question tokens through final data '
      'line identical within each pair. Only suffix changes; length, final position and lexical context '
      'are a single intervention, not isolated. Preserve original models, 24 pilot guards then 80 targets, '
      'detectors and guard criterion. Require .55 strict hue each frame and .65 overall on pilot then test. '
      'Primary: separately require both old detector fits and BOTH object directions at leakage <=.1 for each of '
      '57 previously frozen stable pairs when adding just one fresh cell (body and suffix, both orders) to old 640. '
      'Then include extra guards: old 24 pilot, 24 pilot matching that cell and fixed 256 bird rows; report separately. '
      'Also evaluate joint both bodies per suffix with and without extra guards. '
      'Implication of suffix sensitivity: The-answer suffix must outperform Color suffix by >=20 percentage points '
      'on EACH body for the squared B33 selector before extra guards; no claim of sufficiency. '
      'Show retained-white counts, conditional success and other methods. Compute 9998 off losses, and '
      'paired delta gap RMSE vs zero across these 57 with frozen z rule. This is diagnosis, no new blind claim. '
      'New CUDA work only for the swapped suffixes because final states not inferable from saved prefixes. '
      'Same P4456 engine Qwen3 BF16 SDPA batch 8 pad 64, seed 4440, peak disk budget 8 GiB, GPU 12 GiB free, '
      'RAM 9 GiB and commit, each stage <=1800s. No registration, upload or weight update.')

def design():
    need(file_sha(prior.D/'index.json')==REF,'previous frozen run')
    q=prior.questions()
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    cases=[]
    for r in q['cases']:
        f=r['form']
        need(r['text'].endswith(TAIL[f]),'ending')
        text=r['text'][:-len(TAIL[f])]+TAIL[1-f]
        tokens=tok.encode(text,add_special_tokens=False)
        p=r['pos'][2]
        need(tokens.ids[:p+1]==r['ids'][:p+1] and tok.decode(tokens.ids)==text and p<len(tokens.ids)-1
             and len(tokens.ids)<=64 and set(re.findall('[a-z]+',text.lower())).isdisjoint(q['design']['colors']),'prefix check')
        cases.append(dict(r,text=text,case_id='s'+r['case_id'][1:],ids=tokens.ids,pos=r['pos'][:3]+[len(tokens.ids)-1]))
    need(len({x['text'] for x in cases+q['cases']+prev.questions()['cases']})==2496,'novel')
    q=dict(q,cases=cases)
    p=read(prior.PLAN)
    scripts=p['analysis']['selection']['scripts'].copy()
    scripts[Path(__file__).name]=file_sha(Path(__file__))
    p.update(title='P4457 交换答题尾句的同题配对复核',objective='分开新题干和答题尾句造成的变化。',
       hypothesis='同样题干下，两种尾句带来的平方读出双向通过率相差至少 20 个百分点且方向固定。',
       principle='保持对象、部位、次序、题干相同，只互换尾句，复用另两格。',
       alternatives='题干本身造成偏移、两者交互、物名泄漏、相对位置、长度变化。',criteria=RULE,
       analysis=dict(method_version='p4457-swap-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
         selection=dict(scripts=scripts,prior=REF,arms=ARMS),required_artifact_roles=['native_field','case_results']))
    p['dataset'].update(id='p4457-swapped-endings',content_sha256=digest(q),questions_file_sha256=digest(q),
         exposure='Only off-diagonal prompts new; labels not used by detectors.',
         split_manifest_sha256=digest([(r['case_id'],r['stage']) for r in cases]))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest([r['ids'] for r in cases]),questions_file_sha256=digest(q))
    validate_plan(p)
    return p,q

def predict():
    with np.load(prior.D/'detector.npz') as saved:params={k:saved[k] for k in saved.files}
    results={}
    for j in (33,34):
        x=score.product(prev.D/'evaluation',j)
        y=np.concatenate([score.product(D/folder,j) for folder in ['test','pilot']])
        for f in (0,1):
            ix=np.flatnonzero(np.arange(640)//4%2==f)
            gram=y@x[ix].T
            k=f'b{j}_product_{f}'
            results[k]=gram@params[k]
            if j==33:
                results[f'square33_{f}']=results[k]**2
                results[f'single33_{f}']=y[:,params[f'unit_{f}']]*params[f'scale_{f}']
                k=f'kernel33_{f}'
                results[k]=(gram**2)@params[k]
            else:
                k=f'unit9998_{f}'
                results[k]=(y[:,9998:9999]@x[ix,9998:9999].T)@params[k]
    return results

def evaluate(q,first):
    prefix={}
    for folder,n in [('test',640),('pilot',192)]:
        for k in [0,8,16,24,32,40]:
            with np.load(D/folder/f'states_{k:02d}.npz') as s,np.load(prior.D/folder/f'states_{k:02d}.npz') as old:
                x=s['states'][:,:,:3]
                y=old['states'][:,:,:3]
                prefix[folder+str(k)]=[int((x!=y).sum()),int(x.size),float(np.max(abs(cap.as_float(x)-cap.as_float(y))))]
    cal,_,_,_,pr=score.batch(dict(q,cases=q['cases'][:192]),D/'pilot')
    test,_,_,_,ts=score.batch(dict(q,cases=q['cases'][192:]),D/'test')
    data=predict()
    if first:np.savez(D/'outputs.npz',**data)
    with np.load(D/'outputs.npz') as saved:
        need(all(np.array_equal(saved[k],v) for k,v in data.items()),'read back')
    with np.load(prior.D/'outputs.npz') as saved:old={k:saved[k] for k in saved.files}
    q0=prior.questions()
    original=score.batch(dict(q0,cases=q0['cases'][192:]),prior.D/'test')[-1]
    flat=[original,ts]
    t=score.identity()
    pairs=score.read_pairs()
    a,c=read(prev.D/'conclusion.json')['linear']
    summary=dict(scope=RULE,prefix=prefix,pilot=cal,test=test,cells={})
    rows=[]
    for body in (0,1,-1):
        for tail in (0,1):
            bodies=(0,1) if body<0 else (body,)
            code=str(body)+'_'+str(tail)
            groups=[(x^tail,np.flatnonzero(np.arange(640)//4%2==x),np.flatnonzero(np.arange(192)//4%2==x)) for x in bodies]
            rec=[flat[which][j] for which,ix,_ in groups for j in ix]
            ids=np.concatenate([t[ix] for _,ix,_ in groups])
            eligible=np.array([r['base']=='white' for r in rec])
            stable=np.array([eligible[ids==j].all() for j in range(160)])[pairs].all(1)
            effects=np.array([r['delta'] for r in rec])
            pred=np.array([a-c*r['z'] for r in rec])
            def gap(x):
                by=np.stack([x[ids==j] for j in range(160)])
                return by[pairs[:,0]]-by[pairs[:,1]]
            entry=dict(stable=int(stable.sum()),white=int(eligible.sum()),white_lost=sum(
                r['base']=='white' and r['off']!='white' for r in rec),rmse=rms(gap(effects-pred)),null=rms(gap(effects)),methods={})
            for method in ('b33_product','b34_product','unit9998','kernel33','single33','square33'):
                inside=np.ones(160,bool)
                full=inside.copy()
                for f in (0,1):
                    key=method+'_'+str(f)
                    v=old[key]
                    block=np.concatenate([v[:640]]+[data[key][ix] if which else v[640+ix] for which,ix,_ in groups])
                    guards=np.concatenate([v[1280:1472],v[1664:]]+
                        [data[key][640+p] if which else v[1472+p] for which,_,p in groups])
                    positive=np.r_[t,ids][:,None]==np.arange(160)
                    m=np.where(positive,block,np.inf).min(0)
                    h=np.where(positive,0,abs(block)).max(0)
                    inside&=(m>0)&(h<=.1*m)
                    full&=inside&(abs(guards).max(0)<=.1*m)
                subtotal={}
                for force,v in [('in',inside),('all',full)]:
                    wins=v[pairs].all(1)
                    subtotal[force]=dict(targets=int(v.sum()),joint=int(wins.sum()),stable=int((wins&stable).sum()))
                entry['methods'][method]=subtotal
                rows.append(dict(body=body,tail=tail,method=method,stable=int(stable.sum()),
                     joint=subtotal['in']['joint'],joint_extra=subtotal['all']['joint'],stable_hits=subtotal['in']['stable'],
                     stable_hits_extra=subtotal['all']['stable']))
            summary['cells'][code]=entry
    def count(i,k):return summary['cells'][str(i)+'_'+str(k)]['methods']['square33']['in']['joint']
    summary['suffix_pass']=all(count(i,0)-count(i,1)>=.2*57 for i in (0,1))
    host.write(D,summary,pr+ts,[],first)
    src.write_csv(D/'summary.csv',rows)

def inventory():
    return {p.relative_to(D).as_posix():file_sha(p) for p in D.rglob('*') if p.is_file() and p!=D/'index.json'}

def main(args):
    check_write(ROOT,8*2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(src.inventory(addr.D)==read(addr.D/'index.json')['files'] and
         src.inventory(b.D)==read(b.D/'index.json')['files'] and bird.inventory()==read(bird.D/'index.json')['files'],'prior fields')
    need(prior.inventory()==read(prior.D/'index.json')['files'],'previous inventory')
    if args.action=='local':
        import gc
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                for split,rows in [('pilot',q['cases'][:192]),('test',q['cases'][192:])]:
                    folder=D/split
                    folder.mkdir()
                    batch=dict(q,cases=rows)
                    host.engine.run(batch,folder,read(b.D/'selection.json'),ARMS,folder,PLAN,PF,RULE,fresh=True,gate=prior.gate)
                    with np.load(folder/'base.npz') as f:save(folder/'gate.json',dict(rates=prior.gate(batch,f)))
                    import torch
                    gc.collect()
                    torch.cuda.empty_cache()
                evaluate(q,True)
                need(p==design()[0],'drift')
                idx['state']='completed'
            except BaseException:
                idx['error']=traceback.format_exc()
                raise
            finally:
                idx.update(end=parent.now(),files=inventory())
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==inventory(),'inventory')
    evaluate(q,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())

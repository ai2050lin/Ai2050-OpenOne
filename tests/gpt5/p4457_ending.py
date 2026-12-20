"""P4457 paired ending follow-up. Reuse the successful pilot cell and do not open the failed one."""
import traceback
import p4457_swap as stop
from p4457_swap import (prior,score,addr,b,bird,src,host,Path,BASE,read,save,need,prev,file_sha,np,cap,
 f64,margin,rms,color,check_write,digest,runtime_identity,parent,validate_plan,GpuLease,ARMS)
ROOT=stop.ROOT.parent/'ending'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
OLD=stop.D/'pilot'
REF='1d3c8a878022b00a7393c514802c10783ed5418b5b207f576c5804d77016ed8a'
RULE=('P4457 restricted diagnostic. Original two-body gate failed on A+Color 43/96, no test rows viewed. '
      'Do not open that cell. B+The answer is passed 89/96. Reuse saved pilot fields; add only 80 x 4 B+The answer is. '
      'Keep original >=55% per-cell gate, >=65% aggregate over both endings for body B. Check old B+Color gate. '
      'Keep original threshold and 57 fixed pairs. Same frozen score, linear B33 compared with square of same readout; '
      'no re-fitting. Compare performance loss after adding A+original, B+original, B+Color individually to 640 original '
      'prompts. Use 24 old, corresponding pilot cell and 32 bird guards separately. Match two orders per target. '
      'Conditionally report stable white, target minimum and protective maxima. Predict paired delta changes with '
      'same frozen formula vs zero on each. Require improvement >=20 percentage points from Color to The answer is '
      'on B before additional guards; cannot establish original two-body hypothesis. '
      'Check all-layer prefixes on identical data positions, treat small numeric changes as confound. '
      'Suffix includes position and length. Post-exposure restricted scope, no fresh confirmation claim, no model '
      'editing, registration or upload. Single Qwen3-14B BF16 SDPA 8x64 seed 4440 <=1800s disk 4 GiB '
      'free GPU 12GiB RAM and commit 9GiB.')

def design():
    need(file_sha(stop.D/'index.json')==REF and not (stop.D/'test').exists(),'gate')
    p,q=stop.design()
    need(read(OLD/'questions.json')==dict(q,cases=q['cases'][:192]),'pilot')
    with np.load(OLD/'base.npz') as f:
        counts=(color(f['scores'],q)>=0).reshape(24,2,4).sum((0,2))
        need(tuple(counts)==(43,89),'pilot counts')
    q=dict(q,cases=[r for r in q['cases'][192:] if r['form']==1])
    need(len(q['cases'])==320 and all(r['text'].endswith(stop.TAIL[0]) for r in q['cases']),'only passed cell')
    scripts=p['analysis']['selection']['scripts'].copy()
    scripts[Path(__file__).name]=file_sha(Path(__file__))
    p.update(title='P4457 仅在两种答题尾句均过门的新乙题干做同题配对',criteria=RULE,
        hypothesis='同一新乙题干用原答题尾句时平方双向通过率高至少 20 个百分点。',
        principle='重用已通过的试跑单元和旧三组数据，只采缺失的 320 道新乙题。',
        analysis=dict(method_version='p4457-ending-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(scripts=scripts,failed=REF,prior=stop.REF,arms=ARMS),required_artifact_roles=['native_field','case_results']))
    p['dataset'].update(id='p4457-ending-b',case_count=320,content_sha256=digest(q),questions_file_sha256=digest(q),
        exposure='Pilot complete, one valid cell only, never evaluate failed cell.',
        split_manifest_sha256=digest([r['case_id'] for r in q['cases']]))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest([r['ids'] for r in q['cases']]),
        questions_file_sha256=digest(q))
    validate_plan(p)
    return p,q

def gate(q,values):
    rate=float((color(values['scores'],q)>=0).mean())
    control=read(prior.D/'test/gate.json')['rates'][1]
    need(min(rate,control)>=.55 and (rate+control)/2>=.65,'gate '+str(rate))
    return rate

def evaluate(q,first):
    need(q==read(D/'questions.json'),'identity')
    test=prior.D/'test'
    oldq=read(test/'questions.json')
    ix=np.flatnonzero(np.arange(640)//4%2==1)
    pilot=np.flatnonzero(np.arange(192)//4%2==1)
    for r,i in zip(q['cases'],ix,strict=True):
        s=oldq['cases'][i]
        need(r['text'][:-len(stop.TAIL[0])]==s['text'][:-len(stop.TAIL[1])] and
             r['ids'][:r['pos'][2]+1]==s['ids'][:s['pos'][2]+1],'prefix')
    prefix={}
    for j in [0,8,16,24,32,40]:
        with np.load(D/f'states_{j:02d}.npz') as x,np.load(test/f'states_{j:02d}.npz') as y:
            a=x['states'][:,:,:3]
            c=y['states'][:,ix,:3]
            prefix[str(j)]=[int((a!=c).sum()),int(a.size),float(np.max(abs(cap.as_float(a)-cap.as_float(c))))]
    with np.load(D/'base.npz') as raw,np.load(D/'off.npz') as off,np.load(D/'sham.npz') as sham:
        rate=gate(q,raw)
        need(all(np.array_equal(raw[k],sham[k]) for k in raw.files) and not off['product'].any(),'sham')
        need(all(np.array_equal(raw[k],off[k]) for k in ['up','gate']),'target')
        current=(color(raw['scores'],q),color(off['scores'],q),f64(raw['product']),
                 margin(off['raw'].astype(float),q)-margin(raw['raw'].astype(float),q))
    with np.load(test/'base.npz') as raw,np.load(test/'off.npz') as off:
        reference=(color(raw['scores'],q),color(off['scores'],q),f64(raw['product']),
                 margin(off['raw'].astype(float),q)-margin(raw['raw'].astype(float),q))
    for j in (31,32,33,34):
        with np.load(D/f'natural_b{j}.npz') as f:cap.verify({k:f[k] for k in f.files})
    cols=q['design']['colors']
    cases=[]
    for i,r in enumerate(q['cases']):
        cases.append(dict(case_id=r['case_id'],noun=r['noun'],role=r['role'],order=r['order'],
            base=cols[current[0][i]] if current[0][i]>=0 else 'tie_or_noncolour',
            off=cols[current[1][i]] if current[1][i]>=0 else 'tie_or_noncolour',
            z=float(current[2][i]),delta=float(current[3][i]),paired=oldq['cases'][ix[i]]['case_id']))
    X=score.product(prev.D/'evaluation',33)
    y=np.concatenate([score.product(D,33),score.product(OLD,33)[pilot]])
    added={}
    with np.load(prior.D/'detector.npz') as params,np.load(prior.D/'outputs.npz') as v:
        old={}
        for f in [0,1]:
            key='b33_product_'+str(f)
            select=np.arange(640)//4%2==f
            added[f]=(y@X[select].T)@params[key]
            old[f]=v[key]
    if first:np.savez(D/'outputs.npz',a=added[0],b=added[1])
    with np.load(D/'outputs.npz') as v:need(np.array_equal(v['a'],added[0]) and np.array_equal(v['b'],added[1]),'out')
    t=score.identity()
    pairs=score.read_pairs()
    data=dict(rate=rate,prefix=prefix,cells={})
    audit=[]
    intercept,slope=read(prev.D/'conclusion.json')['linear']
    for key in ['A_long','B_long','B_short']:
        body=0 if key=='A_long' else 1
        sel=ix if body else ix-4
        ps=pilot if body else pilot-4
        base,off,z,delta=current if key=='B_long' else [v[sel] for v in reference]
        white=base==cols.index('white')
        stable=white.reshape(-1,2,2).all(1).reshape(-1)[pairs].all(1)
        def diff(x):
            a=x.reshape(-1,2,2).transpose(0,2,1).reshape(160,2)
            return a[pairs[:,0]]-a[pairs[:,1]]
        entry=dict(stable=int(stable.sum()),white=int(white.sum()),lost=int((white&(base!=off)).sum()),
            rmse=rms(diff(intercept-slope*z-delta)),null=rms(diff(delta)),methods={})
        for method in ('linear','square'):
            keep=np.ones(160,bool)
            expanded=keep.copy()
            for f in [0,1]:
                v=old[f]
                new=added[f][:320] if key=='B_long' else v[640+sel]
                pilot_data=added[f][320:] if key=='B_long' else v[1472+ps]
                guards=np.concatenate([v[1280:1472],v[1664:],pilot_data])
                block=np.concatenate([v[:640],new])
                target=np.r_[t,t[sel]][:,None]==np.arange(160)
                if method=='square':
                    block=block**2
                    guards=guards**2
                m=np.where(target,block,np.inf).min(0)
                h=np.where(target,0,abs(block)).max(0)
                extra=abs(guards).max(0)
                keep&=(m>0)&(h<=m*.1)
                expanded&=keep&(extra<=m*.1)
                for j in range(160):
                    audit.append(dict(cell=key,method=method,fit=f,target=j,
                        noun=q['cases'][j//2*4]['noun'],role=j%2,m=m[j],h=h[j],extra=extra[j]))
            sub={}
            for tag,vec in [('within',keep),('expanded',expanded)]:
                ok=vec[pairs].all(1)
                sub[tag]=dict(targets=int(vec.sum()),joint=int(ok.sum()),retained=int((ok&stable).sum()))
            entry['methods'][method]=sub
        data['cells'][key]=entry
    def joint(key):return data['cells'][key]['methods']['square']['within']['joint']
    data['restricted_pass']=joint('B_long')-joint('B_short')>=.2*57
    host.write(D,data,cases,[],first)
    src.write_csv(D/'audit.csv',audit)

def main(args):
    check_write(ROOT,4*2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(stop.inventory()==read(stop.D/'index.json')['files'] and prior.inventory()==read(prior.D/'index.json')['files'] and
         src.inventory(b.D)==read(b.D/'index.json')['files'] and src.inventory(addr.D)==read(addr.D/'index.json')['files'],'parents')
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                host.engine.run(q,D,read(b.D/'selection.json'),ARMS,D,PLAN,PF,RULE,fresh=True,gate=gate)
                evaluate(q,True)
                need(p==design()[0],'drift')
                idx['state']='completed'
            except BaseException:
                idx['error']=traceback.format_exc()
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'inventory')
    evaluate(q,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())

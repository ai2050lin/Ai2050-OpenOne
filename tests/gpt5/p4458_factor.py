"""P4458 post hoc readout stress test. All inference is a function of native B33 products."""
import traceback,csv,json
import p4458_run as main
import p4458_metrics as metrics
from p4458_run import (np,T,TRAIN,PILOT,INDICES,frozen,host,prev,src,read,save,file_sha,Path,
                   fit,check_write,digest,need,validate_plan,original_answers,raw,parent,f64,runtime_identity)
ROOT=main.ROOT/'factor'
D=ROOT/'local'
PF=ROOT/'preflight.json'
REF='e92641c26b169a8824670259045dbb6e51b9c0c9b75dbd44252d9e5057131f2b'
RULE=('All known material, diagnostic only. Distinguish role from name at B33 last-position product. '
      'For each old fit frame separately use exactly the fixed ridge s(x) from P4457. Name evidence n_i = '
      'sum of two scores for object i. Compare (1) P4457 squared baseline, (2) per-part global score summed '
      'across all names, (3) native one-unit role threshold, (4) ridge on top 16 native products, (5) full '
      'ridge by independent calibration names. Use first 12 of 24 non-target foods with both old frames and '
      'new A; never use B in primary. Show B-long calibration on same 12 separately. B-short always held. '
      'Rank role units by worst signed standardized separation over all fit frame/order cells normalized by '
      'global standard deviation, sign and midpoint from training means only. Fit slope without intercept '
      'after feature centering with L2 lambda 0.01 mean Gram diagonal. Target = +1 inside, -1 outside. '
      'For each gate d, multiply n_i squared by 0-1 step matching target sign. Opposite sign or zero gives 0. '
      'Also compare smooth clipped (1+sign*d)/2 gate, sign times original score squared and 1 if name-only '
      'screen ignoring opposite part, no extra power. No query ID/order/template/role at inference. '
      'Failure attribution: compute diagnostic ideal gate using true roles on food only, disallow as method. '
      'Keep complete guard sets including calibration foods, plus same tests excluding first 12 calibration '
      'foods. No tuning on outcome, no interpretation as actual model editing. Primary = 16-unit hard gate '
      'on n_i squared with no B training. Require >90% role accuracy on both orders of A,B-long,B-short, '
      'and joint expanded two-way pass on at least half of 57 frozen pairs and 50% of pairs still white '
      '(>=12 still white each cell), using <=.1 worst leakage and BOTH old fits. Per-cell and all-cell '
      'tests incl all 2336 prompts as hard union. Report true amplitudes and counterexamples. '
      'No GPU, local only, CPU 300s, disk 512MiB. No registration or upload.')

def design():
    need(file_sha(main.D/'index.json')==REF,'parent')
    p=main.design()
    scripts=dict(p['analysis']['selection']['scripts'])
    scripts[Path(__file__).name]=file_sha(Path(__file__))
    p.update(title='P4458 分开识别物名与部位，定位跨模板选择失败的必要条件',
      criteria=RULE,principle='物名证据乘独立部位判据，先比较单元、16 单元和全量，再查泄漏上界。',
      alternatives='幅度塌陷、部位竞争、同色近邻与外加判据。',hypothesis='16 个原生单元能在未用于拟合的新乙判别部位并保护其他物体。',
      analysis=dict(method_version='p4458-factors-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
           selection=dict(p['analysis']['selection'],scripts=scripts,parent=REF),required_artifact_roles=['case_results']))
    validate_plan(p)
    return p

def groups(add_b):
    old=[1600+v[:48] for v in TRAIN]
    cells=old+[PILOT['A'][:48]]
    if add_b:cells.append(PILOT['B'][:48])
    return [v[np.arange(len(v))%4//2==order] for v in cells for order in (0,1)]

def ranking(x,cells):
    v=np.concatenate(cells)
    mu=x[v].mean(0)
    sd=x[v].std(0)
    signed=np.array([(x[ix[1::2]]-x[ix[::2]]).mean(0) for ix in cells])
    side=np.where(signed.mean(0)>0,1.,-1.)
    sep=(signed*side).min(0)/np.maximum(sd,1e-12)
    sep[sd<1e-12]=-np.inf
    order=np.argsort(-sep,kind='stable')
    need(np.isfinite(sep[order[15]]),'features')
    return order,mu,side,sep,signed

def estimate(x,idx,y):
    mu=x[idx].mean(0)
    a=x-mu
    z=a[idx]
    gram=z@z.T
    gram.flat[::len(idx)+1]+=.01*gram.diagonal().mean()
    vec=z.T@np.linalg.solve(gram,y[idx])
    return a@vec,vec,mu

def gates(x,baseline,tags):
    truth=tags*2-1
    shape=baseline.shape[:2]
    def repeat(a):return np.broadcast_to(a[None],shape)
    yield 'sum',baseline[:,:,1::2].sum(2)-baseline[:,:,::2].sum(2),None
    for add_b in [False,True]:
        cells=groups(add_b)
        idx=np.concatenate(cells)
        need(np.all(truth[idx]==np.tile([-1,1],len(idx)//2)) and len(set(idx))==len(idx),'training order')
        order,mu,sign,sep,signed=ranking(x,cells)
        prefix='cal_' if add_b else 'hold_'
        j=order[0]
        params=dict(ids=order[:16],direction=sign[order[:16]],center=mu[order[:16]],score=sep[order[:16]],
                    signed=signed[:,order[:16]],train=idx)
        yield prefix+'single',repeat((x[:,j]-mu[j])*sign[j]),params
        for name,data in [('top16',x[:,order[:16]]),('all',x)]:
            out,w,center=estimate(data,idx,truth)
            yield prefix+name,repeat(out),dict(weight=w,mean=center)

def rates(score,role,ix):
    return [float((((role[s]*2-1)*score[:,s])>0).mean(1).min()) for s in
            (ix,ix[np.arange(len(ix))%4<2],ix[np.arange(len(ix))%4>=2])]

def checks(pred,ix,ext,hold,pairs,stable):
    pos=T[ix,None]==np.arange(160)
    m=np.where(pos,pred[:,ix],np.inf).min(1)
    same=T[ix,None]==(np.arange(160)^1)
    h1=np.where(same,pred[:,ix],0).max(1)
    h2=np.where(~(pos|same),pred[:,ix],0).max(1)
    extra=pred[:,ext].max(1)
    held=pred[:,hold].max(1)
    alive=m>0
    out=dict(live=int(alive.all(0).sum()),stable_pairs=int(stable.sum()))
    for name,h in [('opposite',h1),('nonself',h2),('within',np.maximum(h1,h2)),
                  ('held',np.maximum(np.maximum(h1,h2),held)),('expanded',np.maximum(np.maximum(h1,h2),extra))]:
        ok=(alive&(h<=.1*m)).all(0)
        win=ok[pairs].all(1)
        out[name+'_targets']=int(ok.sum())
        out[name]=int(win.sum())
        out[name+'_white']=int((win&stable).sum())
    return out,(m,h1,h2,extra)

def evaluate(first):
    q=main.rows()
    x=f64(raw('natural_b33.npz'))
    base=metrics.outputs(x)
    name=base[:,:,::2]+base[:,:,1::2]
    n2=np.repeat(name**2,2,axis=2)
    role=np.array([r['role'] for r in q])
    need((role[:1600]==T[:1600]%2).all(),'roles')
    oldpairs=frozen.read_pairs()
    labels=original_answers()
    test=dict(INDICES,union=np.arange(640,1600))
    params={}
    gate_table=[]
    rows=[]
    detail=[]
    def assess(method,v):
        for cell,added in test.items():
            ix=np.r_[0:640,added]
            extra=metrics.expanded(cell) if cell!='union' else np.arange(1600,2336)
            # Do not exclude any in-set or bird rows. Extra foods 0..11 are calibration names.
            unseen=np.array([i for i in extra if i>=2080 or q[i]['item']>=12])
            if method=='ideal':
                extra=extra[extra<2080]
                unseen=unseen[unseen<2080]
            stable=np.asarray([(labels[added][T[added]==j]=='white').all() for j in range(160)])[oldpairs].all(1)
            data,values=checks(v,ix,extra,unseen,oldpairs,stable)
            rows.append(dict(method=method,cell=cell,**data))
            if method in ['joint','hold_top16_hard','cal_top16_hard','ideal','name']:
                for j in range(160):
                    for f in (0,1):
                        m,h,o,e=[float(a[f,j]) for a in values]
                        detail.append(dict(method=method,cell=cell,fit=f,target=j,noun=q[j//2*8]['noun'],role=j%2,
                          minimum=m,opposite=h,other_name=o,extra=e,pass_all=m>0 and max(h,o,e)<=.1*m))
    assess('joint',base**2)
    assess('name',n2)
    target_sign=np.where(np.arange(160)%2,1.,-1.)
    # Counterfactual upper diagnostic for how much a flawless role classifier could help.
    assess('ideal',n2*((role[:,None]*2-1)==target_sign))
    dists={}
    for key,d,param in gates(x,base,role):
        if param is not None:params.update({key+'_'+n:v for n,v in param.items()})
        params[key+'_raw']=d
        for cell,added in dict(INDICES,old0=TRAIN[0],old1=TRAIN[1]).items():
            positions=rates(d,role,added)
            gate_table.append(dict(method=key,cell=cell,both=positions[0],NP=positions[1],PN=positions[2]))
            dists[key,cell]=positions
        delta=d[:,:,None]*target_sign
        assess(key+'_hard',n2*(delta>0))
        assess(key+'_mask',base**2*(delta>0))
        if key.endswith(('all','top16')):assess(key+'_smooth',n2*np.clip(.5+.5*delta,0,1))
    for name,alias in [('A','A'),('B','B'),('S','S')]:
        ref=read(main.D/'conclusion.json')[alias]
        need(any(r['method']=='joint' and r['cell']==name and r['within']==ref['within'] and
                 r['expanded']==ref['extra'] for r in rows),'baseline')
    vote=all(min(dists['hold_top16',k][1:])>.9 for k in INDICES)
    good=all(r['expanded']>=29 and r['stable_pairs']>=12 and r['expanded_white']>=.5*r['stable_pairs']
         for r in rows if r['method']=='hold_top16_hard' and r['cell']!='union')
    report=dict(scope=RULE,accuracy=vote,transfer=good,passed=vote and good,gate=gate_table,selectors=rows)
    host.write(D,report,rows,[],first)
    src.write_csv(D/'targets.csv',detail)
    src.write_csv(D/'roles.csv',gate_table)
    if first:np.savez(D/'probes.npz',**params)
    with np.load(D/'probes.npz') as saved:
        need(set(saved.files)==set(params) and all(np.array_equal(saved[k],v) for k,v in params.items()),'parameters')

def main_run(args):
    check_write(ROOT,512*2**20)
    p=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    main.verify_data()
    need(src.inventory(main.D)==read(main.D/'index.json')['files'],'prior')
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            evaluate(True)
            need(p==design(),'drift')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'inventory')
    if args.action=='verify':evaluate(False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main_run(src.arguments())

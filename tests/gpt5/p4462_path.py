"""P4462 reciprocal natural product swaps. All prompts and endpoints already exposed."""
import os,traceback
import p4462_run as e
from p4462_run import (np,Path,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
  f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,NINE,HERE,a,WHITE,c)
ROOT=e.ROOT.parent/'path'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='05ed4254137be7e6645688028da197f58d0a1129901b6a36b219040465e68fc5'
ARMS=['base','unit','control','eight','nine','rest','mlp','all']
CLAMP=['unit','nine']
START=['old0','old1','A','B']
RULE=('Exposed Qwen3-14B natural implicit colours. Within each role and order swap B34 final products '
 'reciprocally between two objects. 57 original near-margin pairs, 57 random different pairs from '
 'the very same endpoint pool without replacement seed 4462 excluding peanut/cashew demo, '
 'plus peanut/cashew separately. Counts not independent. Two word orders, four long forms. '
 'Force only U9998, 15391, other eight, nine, complementary products, all products, or all hs35 last '
 'including the residual; no prefix exchange. Continue B35-39 freely. Separately for U9998 and nine '
 'block the suffix response after B34..38 by feeding back the recipient natural attention and MLP '
 'writes of every remaining block, preserving both BF16 additions and recomputing final norm. '
 'Check exact baseline replay, natural product source, unchanged prefixes, direct cut at hs40, '
 'matched all-hs35 positive control. Primary sufficiency: donor margin and centred 11-vector '
 'RMSE <=.25 of no swap in each frame and each cohort, on all pairs and those still both '
 'unique full-vocab white in both orders (>=15 pairs and >=12 names), no white loss on retained. '
 'Positive control must meet both RMSE thresholds for interpretation as transfer; report deviations '
 'otherwise. Report fixed white-shift oracle using observed M to separate nonwhite changes. '
 'For localized causal modulation also require RMS change of M >=.25 logits and >=.10 of donor '
 'difference, not sufficient for identity. Report max, signs, dose, ties, ordered losses, same token '
 'length, freely recomputed versus cut RMS and paired errors. Heterogeneity and compensation descriptive. '
 'No new factual labels, no edits. CUDA BF16 SDPA batch8 pad64 seed4440. >=12GiB GPU free, >=9GiB RAM, '
 '2700s GPU and 5GiB disk. No registration or upload.')

def pairing(rows):
    need(file_sha(e.D/'index.json')==REF and file_sha(e.D/'groups.json')==
         read(e.D/'index.json')['files']['groups.json'],'cohorts')
    info=read(e.D/'groups.json')['old0']
    example=[65,69]
    pool=[x for x in info['remainder'] if x!=example]
    chosen=np.random.default_rng(4462).choice(len(pool),size=57,replace=False)
    groups=dict(fixed=info['fixed'],random=[pool[j] for j in chosen],demo=[example])
    need(len({tuple(v) for pairs in groups.values() for v in pairs})==115,'pairs')
    ix=[]
    for tag,pairs in groups.items():
        for frame in START:
            for pair in pairs:
                for i,j in e.endpoint(frame)[pair].T:
                    x,y=rows[i],rows[j]
                    need(x['noun']!=y['noun'] and all(x[k]==y[k] for k in ['form','phrase','role','order']),'align')
                    if tag=='demo':need((x['noun'],y['noun'])==('peanut','cashew'),'demo')
                    ix.extend([int(i),int(j)])
    return dict(groups=groups,indices=ix)

def design():
    p,full,_=c.design()
    sel=pairing(full['cases'])
    q=dict(full,cases=[full['cases'][i] for i in sel['indices']])
    size=len(q['cases'])
    need(size==1840,'size')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__),HERE/'p4462_run.py',HERE/'p4462_score.py',HERE/'p4462_cuda.py',HERE/'p4462_effect.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4462 同白物体间互换 9998 及九项，再阻断 B35 至 B39 的随动',
        objective='分开 B34 单单元调分、整条事实传递与后五层的后续响应。',
        hypothesis='移入 9998 的自然乘积足够使白色分差及竞争色接近另一个物体。',
        principle='同部位双向干预，固定接收者前缀。逐段锁定注意力和 MLP 写入评估下游反应。',
        alternatives='全局白色调分、同色差预筛、残差或其他单元携带、后续补偿。',criteria=RULE,
        dataset=dict(p['dataset'],id='p4462-path',case_count=size,content_sha256=digest(q),
          questions_file_sha256=digest(q),split_manifest_sha256=digest(sel)),
        analysis=dict(method_version='p4462-product-path-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=REF,donors=digest(sel),scripts=scripts,arms=ARMS),
          required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest([v['ids'] for v in q['cases']]),
        questions_file_sha256=digest(q),capture=dict(layers=list(range(33,41)),readouts=['answer'],
        batch=8,pad=64,arms=ARMS,clamp=CLAMP,donors=digest(sel),
        targets=['B34/U'+str(v) for v in NINE],boundary='Final product input to down_proj, recipient prefix.'))
    validate_plan(p)
    return p,q,sel

def main(args):
    import p4462_cuda as gpu
    import p4462_effect as effect
    check_write(ROOT,5*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    e.verify_data()
    need(src.inventory(e.D)==read(e.D/'index.json')['files'],'source')
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                save(D/'split.json',sel)
                gpu.run(q,sel)
                host.write(D,*effect.score(q,sel),first=True)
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
    if args.action=='verify':host.write(D,*effect.score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())

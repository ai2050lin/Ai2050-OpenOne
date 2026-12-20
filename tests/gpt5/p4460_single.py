"""Controlled two-stage mediation. Only nine B34 products reach the output."""
import traceback
import p4460_run as r
from p4460_run import (np,D as CPU,Path,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
  f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,NINE,HERE,t,m,g,a)
import p4460_path as h
ROOT=r.ROOT/'single'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
DATA=t.D
OLD={'base':'000','full':'shared_in','Z11':'001','C11':'first_in'}
ARMS=['base','full']+[k+tag for k in 'ZC' for tag in ['11','10','01','00o','10o','01o']]
REF='2225fa8eaf88876e3ced9264e7c1d51aca99f59a5bdcb11e2eb9b48e1e3fc25a'
RULE=('Qwen3-14B P4460 followup on 1600 exposed prompts. Under the same B33 internal-external swap '
 'always keep B34 attention and all but the nine products original. For 9998 and comparison 15391 '
 'separately form an up x SiLU x other-eight cube. Four existing arms must match exactly including '
 'states and logits. Prior single-unit experiments never separated up from gate for this treatment '
 'conditional on the other eight. Distinguish sensitivity inside z from the final effect. Primary: on '
 'ALL rows of each long frame, change in M = max white minus max other raw token score, conditional '
 'on other eight all original and all moved. Test whether moving just up at 9998 replicates moving '
 'the whole unit AND restoring up removes that effect. Require RMS effect >=.25 and both residual ratios '
 '<=.5 in all eight cells. Same D on eligible originally distinct colours, min 10 pairs/order and RMS>=.25. '
 'Can the whole unit alone reproduce the nine D change and rescue it? <=.5 both errors, every long form. '
 'Also count top-token changes, report size and fraction of signed projection with 2000 name-cluster draws '
 'seed 4461, 15391 as parallel contrast. Short descriptive. BF16 SDPA CUDA batch8 pad64 seed4440 '
 'no cache, 12GiB free VRAM, 9GiB available RAM and commit, 5GiB disk, 1800s. No registry or upload.')

def design():
    p,q,_=h.design()
    need(file_sha(h.D/'index.json')==REF,'prior')
    groups={'Z':9998,'C':15391,'shared':NINE}
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__).resolve(),HERE/'p4460_single_cuda.py',HERE/'p4460_single_score.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4460 在其余八项两种状态下单独分离 9998 和 15391 两个乘数',
        objective='确认 9998 乘积内部占比能否传递到最终白色分差和部位色差。',
        hypothesis='交换 9998 上投影足以再现该单元自身引起的白色分差变化，检验能否代替整组。',
        principle='同一 B33 内外互换来源，其他八项保持原态或同时移入，各自交叉单个门与上投影。',
        alternatives='背景依赖、与另外八项共同竞争、阈值效应。',criteria=RULE,
        analysis=dict(method_version='p4460-conditional-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=REF,sets=groups,scripts=scripts,arms=ARMS),
          required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),
        capture=dict(layers=list(range(33,41)),readouts=['answer'],batch=8,pad=64,arms=ARMS,sets=groups,
          targets=['B34/U9998','B34/U15391'],boundary='B34 two conditional single row cubes, last only.'))
    validate_plan(p)
    return p,q,groups

def load_data(panel,k):
    if k in OLD:return (g if k in ['base','full'] else g.c).load_data(panel,OLD[k])
    with np.load(D/(panel[0]+'_'+k+'.npz')) as z:
        return {j:z[j] for j in ['scores','states','raw','up','gate','product']}

def main(args):
    import p4460_single_cuda as engine
    import p4460_single_score as scoring
    check_write(ROOT,5*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(src.inventory(CPU)==read(CPU/'index.json')['files'],'forecasts')
    need(src.inventory(h.D)==read(h.D/'index.json')['files'],'nine trial')
    r.verify_data()
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                save(D/'selection.json',sel)
                engine.run(q,sel)
                host.write(D,*scoring.score(q,sel),first=True)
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
    if args.action=='verify':host.write(D,*scoring.score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())

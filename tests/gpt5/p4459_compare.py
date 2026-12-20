"""P4459 post hoc: Is selection by colour useful over native magnitude?"""
import traceback
from pathlib import Path
import p4459_cube as c
from p4459_cube import (m,a,t,np,CPU,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
    f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,TARGET,HERE)
ROOT=m.ROOT/'compare'
D=ROOT/'local'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
REF='cd7cb7efd6eb1670cd879cc2f9371550d9c4d8050140d31b19c456a6f9281339'
OLD=['000','111','withZ_in','withZ_out']
NEW=['sizeZ','shared','two']
ARMS=OLD+[g+k for g in NEW for k in ['_in','_out']]
RULE=('Follow-up because colour and magnitude selectors share 8/16 and the 17-unit rule failed prediction '
 'on B. All exposed, no modification to original threshold or claim. Prior 17 units vs RMS-size 16 + 9998, '
 'their 9-member intersection, and 9998 plus first 15391. Report actual native-dose transfer and '
 'restoration errors normalized by full D change RMS. Both must be <=.5 in each long frame. '
 'Require >=10 percent relative error reduction on both directions in EACH frame to prefer colour selection. '
 'Primary endpoints only; 2000 paired bootstrap samples by name seed 4459 for error differences. '
 'Report same-white pair scores and worst non-target shift. For 17s compare two fixed predictors '
 'before outcome: constant discovery scale and per-case unperturbed final inverse RMS, no re-tuning. '
 'Does either forecast of the size-based unit set reach <=.5 RMS error relative to its treatment on '
 'all long frames? Four endpoints replay exactly. BF16 CUDA SDPA batch8 pad64 seed4440 '
 '12GiB free VRAM, 9GiB RAM and commit, 4GiB disk, 1800s. No server registration or upload.')

def design():
    p,q,sets=c.design()
    need(file_sha(c.D/'index.json')==REF,'cube')
    sel=dict(sets,sizeZ=sets['size']+[TARGET],two=[TARGET,15391],
        shared=sorted(set(sets['sixteen'])&set(sets['size']))+[TARGET])
    need(len(sel['shared'])==9 and set(sel['two'])<=set(sel['shared']),'shared')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__).resolve(),HERE/'p4459_compare_score.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4459 固定 9998 后比较两种同预算筛选和交集',
        objective='分离 17 项中单元选择、共同成员和幅度的解释。',
        principle='两种 17 项的原生互换与恢复，另测共同 9 项与 2 项，保留 4 个重放端点。',
        hypothesis='按色词筛选比幅度筛选在每个长问法的两个误差都低至少一成。',
        alternatives='共同成员已足够、大幅度主导、上下文改变响应。',criteria=RULE,
        analysis=dict(method_version='p4459-budget-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=REF,sets=sel,scripts=scripts,arms=ARMS),required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),
        capture=dict(layers=list(range(33,41)),readouts=['answer'],batch=8,pad=64,arms=ARMS,sets=sel,
          targets=['B34/U9998','B34/U15391'],boundary='Post-hoc equal-budget groups at B34 last position.'))
    validate_plan(p)
    return p,q,sel

def load_data(panel,k):
    if k in OLD:return c.load_data(panel,k)
    with np.load(D/(panel[0]+'_'+k+'.npz')) as z:return {j:z[j] for j in ['scores','states','raw','up','gate','product']}

def engine_run(q,sel):
    import p4459_cuda as engine
    # Same frozen implementation and prefix. Bind paths, lists and prior endpoint loader for this run only.
    replace=dict(D=D,PF=PF,PLAN=PLAN,ARMS=ARMS,OLD=OLD,load_data=load_data)
    saved={k:getattr(engine,k) for k in replace}
    try:
        for k,v in replace.items():setattr(engine,k,v)
        engine.run(q,sel)
    finally:
        for k,v in saved.items():setattr(engine,k,v)

def main(args):
    import p4459_compare_score as s
    check_write(ROOT,4*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(all(src.inventory(path)==read(path/'index.json')['files'] for path in [CPU,c.D]),'parent inventory')
    m.verify()
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                save(D/'selection.json',sel)
                s.predict(q,sel,True)
                engine_run(q,sel)
                host.write(D,*s.score(q,sel),first=True)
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
    if args.action=='verify':host.write(D,*s.score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())

"""P4459. Complete B34 residual/products/9998 cube and frozen sparse masks."""
import traceback
import p4459_run as m
from p4459_run import (np,Path,t,a,D as CPU,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
    f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,TARGET,BITS,ARMS,OLD,HERE,GROUPS)
ROOT=m.ROOT/'cube'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
OLD_DIR=t.OLD_DIR
DATA=t.D
REF='7a31b5e6963529ef89c3ee0058cbe4dd1a81e5b65fa74655fbf2b55c9d0be7ea'
RULE=('Qwen3-14B frozen exposed P4458 cases. P4459 forecast fixed before collecting new effects. '
 'Three binary pathways: B34 post-attention residual R, other 17407 products O, z9998 Z. '
 'Take each from original or whole last B33 product swap between same noun/order/frame outer and inner. '
 'Four existing corners bit-exact replay mandatory. Fill four missing corners. Add native two-way '
 'intervention of 15391, frozen top16, top16 by size and top16+9998: only import group into base, '
 'or restore it in swap. No gain or artificial dose. Equal count, not matched dose. '
 'For original 252 distinct pairs D=own minus opposite original logit margins summed over both. '
 'Same 4 long frames, >=10 eligible pairs per order and RMS full change>=.25 each. '
 'Can 16+9998 carry the full change? Require BOTH restore residual and transfer error RMS <=.50 '
 'of full change and forecast delta-D RMSE <=.50 of true transfer RMS, better by >=10 percent than '
 'zero, uniform white and projected 9998 for each long frame. No rescue by subgroup or short form. '
 'Additional test: 16 relative to remaining MLP O alone at baseline, error <=.50. '
 'Report individual arms with errors, raw shifts, true colour losses and donor flips, mean marginal '
 'pathway projections over all six orders with 2000 name-cluster draws seed4459, full vs nonwhite split, '
 'M white score change for each row, 57 same-white pairs and worst other-object M. Shared perturbation '
 'diagnoses specificity only. No weight write, no registry. BF16 SDPA CUDA batch8 left pad64 '
 'seed4440 no cache. 12GiB free VRAM, 9GiB RAM and commit, disk 5GiB, 1800s.')

def mask(k,sel):
    if k in BITS:
        r,o,z=map(int,k)
        idx=np.flatnonzero(np.where(np.arange(17408)==TARGET,z,o))
    else:
        group,mode=k.split('_')
        need(mode in ['in','out'],'mode')
        r=int(mode=='out')
        chosen=np.zeros(17408,bool)
        chosen[sel[group]]=True
        idx=np.flatnonzero(chosen!=bool(r))
    return r,idx.tolist()

def design():
    p,q=m.design()
    need(file_sha(CPU/'index.json')==REF,'source')
    sel=read(CPU/'selection.json')['sets']
    need(sel['first']==[15391] and sel['withZ']==sel['sixteen']+[9998] and
         all(len(set(sel[k]))==16 and TARGET not in sel[k] for k in ['sixteen','size']),'selection')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__).resolve(),HERE/'p4459_cuda.py',HERE/'p4459_score.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4459 B34 三路交叉因果实验和 15391 原生单元组检验',
        objective='用新交叉干预检验剩余路径和 16 项加 9998 的预报。',
        hypothesis='16 项加 9998 在每个长问法均能恢复与复现大部分互换效应，且可由参数预测。',
        principle='同一前缀同一读出补完三因子，比较单单元、等数量范数组和预先选定单元组。',
        alternatives='注意力后残差主导、余下单元互补、输出竞争和非线性放大。',criteria=RULE,
        analysis=dict(method_version='p4459-cube-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=REF,sets=sel,scripts=scripts,arms=ARMS,forecast=file_sha(CPU/'forecast.npz')),
          required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),
        capture=dict(layers=list(range(33,41)),readouts=['answer'],batch=8,pad=64,arms=ARMS,sets=sel,
          targets=['B34/U9998','B34/U15391'],boundary='B34 post attention and native products, last only, same-item controlled transfer.'))
    validate_plan(p)
    return p,q,sel

def load_data(panel,k):
    if k in OLD:return t.load_data(panel,OLD[k])
    with np.load(D/(panel[0]+'_'+k+'.npz')) as z:return {j:z[j] for j in ['scores','states','raw','up','gate','product']}

def main(args):
    import p4459_cuda as engine
    import p4459_score as scoring
    check_write(ROOT,5*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(src.inventory(CPU)==read(CPU/'index.json')['files'],'forecast inventory')
    m.verify()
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

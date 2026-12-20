"""Controlled two-stage mediation. Only nine B34 products reach the output."""
import traceback
import p4460_run as r
from p4460_run import (np,D as CPU,Path,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
  f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,NINE,HERE,t,m,g,a)
ROOT=r.ROOT/'path'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
OLD_DIR=t.OLD_DIR
DATA=t.D
OLD={'base':'000','full':'shared_in'}
ARMS=['base','full','up','gate','one','top','size','rest']
REF='75026c867b5e31696523a4f5513f6134c74b9d4b4b49cce6de3eca81b5880ab5'
RULE=('Same 1600 exposed Qwen3-14B inputs as P4459, swapping B33 products across inner and outer of same object '
 'and order, transplant only B34 nine into original context on the final position. Require baseline and '
 'all-B33-to-nine anchor states, 48 raw logits and 16 scores exactly as saved. Cross up and SiLU across '
 'the nine between original and swapped product states. Also transport changes triggered by B33 single '
 '16889, frozen top32 vs size32, rest without top32. Equal count, no rescaling or matched dose claim. '
 'Full here means all B33 swapped then only nine B34 products transplanted. '
 'Original fixed distinct colour pairs, D=external own minus internal colour plus reciprocal for interior. '
 'Long frames need >=10 per order and RMS change >=.25. For up alone require transfer and restoration '
 'relative errors <=.50 wrt full in each long frame. Analogous two-way test for top32 vs its complement. '
 'Use average marginal per order of substitution for projections onto D, report interactions and 2000 '
 'paired bootstrap resamples of names seed4460. Test the sealed prediction of top32-only actual D change: '
 'RMSE <=.50 of zero in every long form. Check 57 paired white margin shifts, worst errors and individual '
 'products. No intervention on weights. CUDA BF16 SDPA no cache, batch8 pad64 seed4440, 12GiB free GPU, '
 '9GiB RAM and commit, disk 5GiB, 1800s. No upload.')

def design():
    p,q=r.design()
    need(file_sha(CPU/'index.json')==REF and file_sha(CPU/'predictions.npz')==
         'd09563cd55ee6e1e95b30f49b64e3b16b4aa4ce4f5d58567ad7a5db8ef72e3a5','forecast')
    groups=read(CPU/'groups.json')['groups']
    need(groups['one']==[16889] and groups['top'][:1]==groups['one'] and
         all(len(set(groups[k]))==32 for k in ['top','size']),'selection')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__).resolve(),HERE/'p4460_cuda.py',HERE/'p4460_path_score.py']:
        scripts[path.name]=file_sha(path)
    p.update(title='P4460 九单元上投影和门的真实互换及 16889 上游组检验',
        objective='检验九项变化由上投影还是门控传递，并核对上游原生预测。',
        hypothesis='单换上投影即可恢复和复现大部分九项的色差作用。检验筛出的 B33 子集是否足够。',
        principle='同一物体内外互换，始终只把九项乘积传回基线。两旧端点相同，分开测上投影和门控。',
        alternatives='门控、上投影交互、多路分散、注意力后补偿。',criteria=RULE,
        analysis=dict(method_version='p4460-native-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=REF,sets=groups,scripts=scripts,arms=ARMS,forecast=file_sha(CPU/'predictions.npz')),
          required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),
        capture=dict(layers=list(range(33,41)),readouts=['answer'],batch=8,pad=64,arms=ARMS,sets=groups,
          targets=['B34/U'+str(x) for x in NINE]+['B33/U16889'],boundary='B33 subsets to B34 9 up and gate, last only.'))
    validate_plan(p)
    return p,q,groups

def load_data(panel,k):
    if k in OLD:return g.load_data(panel,OLD[k])
    with np.load(D/(panel[0]+'_'+k+'.npz')) as z:
        return {j:z[j] for j in ['scores','states','raw','up','gate','product']}

def main(args):
    import p4460_cuda as engine
    import p4460_path_score as scoring
    check_write(ROOT,5*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(src.inventory(CPU)==read(CPU/'index.json')['files'],'forecasts')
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

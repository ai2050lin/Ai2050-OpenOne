"""P4531. Reuse exposed names. No edits or calls to archive services."""
import p4524_base
from p4530_audit import *
R31=R30.parent/'p4531';M31=R31/'material';N31=R31/'capture';D31=N31/'local'
S31=R31/'static';H31=R31/'native';G31=R31/'competition';A31=R31/'anatomy'
HASH31='b0bc333f55d72dd4cfd70cea3dc3f6ba1f263ef3220899229ece4244de678c67'
SPEC31=dict(
 population='Offline Qwen3-14B BF16. P4530 exposed 164 targets with 242 historical names x two orders, 1612 other species x four, four enrollment prompts per target and 155x4 background. Flower, English. No new family, archive, parameter edit, cue or behavior inference. Keep 40/110/14 and 19 as retrospective strata only.',
 test='Does cross-identity competition recover selective response beyond lexical and single-position baselines? Does the native SwiGLU product add information over its input factors? Non-decreasing scalar gates on old signals already limited. New inputs are full name span and actual prompt-end native states. Discovery only.',
 design='No per-target calibration with historical names. All enrollment keys are current scientific and common only. Split by whole family (target and rival together) by alternating sorted family hashes. For any learned transfer train only within the development partition, including its negatives and gallery. Report disjoint-family test, same genus/color, and all-catalog stress separately. Do not use question ids, position, reference, owner, genus or alias table to choose new queries. No conclusions from repeated subject counts.',
 gate='Full-catalog hard success: every positive >=.50 and every non-target absolute <=.10. Track signed order independently. Compare original xy and lexical, embedding and matched query baselines. Require no old losses, >=.05 paired improvement with family-resampled lower bound >0 over both xy and lexical, plus joint correct strong behavior and same-color paired coverage >=20 genera/10 families to progress. Failure: no edit, no dose or threshold sweep. No causal claims.',
 resources='D: 5 GiB additional budget plus reserve. One CUDA replay in BF16 under 2700s, no update, CPU <=1200s per stage. Frozen local snapshot, tokenizer, batched 8x64. Compare all h0..34 at 4 positions and common anchor outputs before accepting. Reuse prior endpoints. Retain native raw missing components, not duplicate residual fields.')
@lru_cache(None)
def prior31():
    check_write(R31,5*2**30);q=prior30();a=read(R30/'audit.json')
    need(file_sha(R30/'audit.json')==HASH31 and all(file_sha(HERE/k)==h for k,h in a['code'].items())and
         all(check30(R30/k)==h for k,h in a['stages'].items()),'prior')
    return q
def check31(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==HASH31 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan31(q,fn,spec,deps=(),files=()):
    return dict(phase=4531,scope=MODE15,receipt=None,parent=HASH31,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC31,detail=spec,
        inputs={k.name:check31(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4531_base.py',Path(fn).name,'p4530_audit.py','p4530_base.py','p4527_mechanism.py','p4527_expansion.py',*files]})
def stage31(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior31();p=plan31(q,calc.__code__.co_filename,spec,deps,files)
    d,ix=begin16(root,p,first)
    try:
        log=cpu_log(d)if first else lambda *a:None
        log('start',0,1)
        with threadpool_limits(limits=3):
            result,cases,rows=calc(q,log)
            if first:save(d/'conclusion.json',result)
            need(read(d/'conclusion.json')==result,'conclusion')
            csv16(d,'cases.csv',cases,first);csv16(d,'pairs.csv',rows,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(cases),len(rows),check31(root),flush=True)
def docs31():return read(M31/'local/questions.json')
def sites31():return panel28(M31)
def split31(families):
    return set(sorted(set(families),key=lambda k:digest([4531,k]))[::2])

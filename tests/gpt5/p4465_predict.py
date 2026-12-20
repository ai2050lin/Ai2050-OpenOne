"""P4465. Seal full-vocabulary first-order predictions BEFORE any new weight intervention."""
import os,traceback,csv,time
import p4464_cross as j
from p4464_cross import (m,r,u,c,a,src,host,cap,Path,need,np,parent,HERE,save,file_sha,read,check_write,
    validate_plan,runtime_identity,digest,GpuLease,color,f64,rms,HUES,prev)
BASE=m.ROOT.parent/'p4465'
ROOT=BASE/'predict'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='0c5ff3f395a693208fddb2acdbe1d94484fdaf9db9c5c7c0c9396dd8d3987896'
UNIT=9998
SCALES={'down':-.25,'up':.25,'half':-.5,'boost':.5}
ARMS={**SCALES,'lastHalf':-.5,'lastBoost':.5,'preHalf':-.5,'preBoost':.5}
METHODS=['flat','scalar','direct','last','full']
RULE=('Prospective prediction of previously untested 0.75,1.25,0.5,1.5 scaling of the B34 Qwen3 down_proj '
 'column 9998 at ALL positions, plus end-only and prefix-only at 0.5 and 1.5. No intervention in forecast '
 'run. All 2048 P4464 questions: old natural responses exposed. New parameter outcomes only. Use old full '
 'hs34 for 376 unique old exchanges and fill missing 1672 prefixes once. BF16 replay score gates. '
 'Clean FP32 shadow layer JVP anchored to each native BF16 input, no derivative of rounding. '
 'Attention softmax, QK RMS, RoPE, MLP and final normalizer. Check against reverse inner products and '
 'local clean drift, fixed gates adjoint relative error <=.002 and last position drift <=.05 RMS relative. '
 'Compute full, end only, direct end without downstream, constant full derivative averaged on 16 pilot '
 'species, or scalar times last z with least squares coefficient on pilot sensitivities. No intervention '
 'labels, post-edit winners or post-edit state used. Add to unedited full logits only for risk forecast '
 'and margin, quantize BF16, evaluate top two before selection; tie or noncolour fails. References and '
 'base replies used for eligibility only. Mark 10 percent highest risk baseline-strict at item and '
 'species levels, before observations. Primary main all, additional holdout remove pilot and P4464 cross '
 'families. No claim unseen natural subjects. Primary small signed doses separately: centered 11 hue '
 'maxima change relative RMS <=.35 vs unchanged, >=10% better than best of unchanged/flat/scalar/direct, '
 '95 percent family bootstrap lower gain positive (2000 seed4465 best baseline reselected per draw), '
 'both orders directionally better. Report full vs last incremental gain. Risk screening require recall '
 '>=80 percent in top decile for both signs at both levels, at least 10 affected species per sign. '
 'Protection requires zero harm; this is a diagnostic not a deployable edit. Secondary larger and '
 'prefix doses, fixed transfer to previously exposed 744 alias and species exchanges. '
 'CUDA 3600s, batch8 pad64 head64, >=12GiB free VRAM, >=9GiB host, D disk 12GiB, no uploads.')
def cohort(q):
    old=read(j.D/'selection.json')
    need(old==j.panel(q),'old selection')
    keep=[k for k,x in enumerate(old['groups']) if x=='alias']
    seen=[old['indices'][i] for i in keep]
    miss=sorted(set(range(2048))-set(seen))
    need(len(keep)==len(set(seen))==376 and len(miss)==1672,'prefix reuse')
    excluded=set(q['cases'][i]['family'] for i in [*range(256),*seen])
    return dict(original=keep,have=seen,missing=miss,excluded=sorted(excluded),
        held=[n for n,x in enumerate(q['cases']) if x['family'] not in excluded])
def design():
    need(file_sha(m.ROOT/'verification.json')==REF,'parent')
    q=c.prior()
    s=cohort(q)
    p=m.base_plan(__file__,[Path(j.__file__),Path(c.__file__),Path(u.__file__),Path(r.__file__),
        HERE/'p4465_tangent.py',HERE/'p4465_rank.py'],
        'P4465 先冻结全词表预测，后做 9998 输出列多剂量干预','事前预测全位置列改变的颜色误伤及排序。',
        '基于自然前向的逐层方向导数可预测全位置参数扰动和受损物种。',
        '复用原场并补全缺失前缀，先保存未编辑模型得到的预报，方向、语序和家族分报。',
        '低精度舍入、前缀传递、上下文饱和、统一偏置或本来优势低。',RULE,'p4465-predict',2048,q,s,
        dict(layers=list(range(34,41)),readouts=['answer'],batch=8,pad=64,targets=['B34/U9998'],
             boundary='Unedited prefix JVP, forecast only.'),dict(parent_verification=REF,scale=ARMS,methods=METHODS))
    p['acquisition']['inputs_sha256']=digest([x['ids'] for x in q['cases']])
    p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,s
def verify_data():
    for module in [r,j]:
        idx=read(module.D/'index.json')
        need(idx['state']=='completed' and file_sha(module.D/'index.json')==
            read(m.ROOT/'verification.json')['runs'][module.__name__]['index'] and
            src.inventory(module.D)==idx['files'],'origin')
        host.reviewed(read(module.PLAN),module.ROOT,read(module.PF)['preflight_id'])
def run_main(args,root,design_fn,compute,judge,prior,gib):
    d=root/'local'
    check_write(root,gib*2**30)
    p,q,s=design_fn()
    if args.action=='check':
        BASE.mkdir(exist_ok=True)
        return host.preflight(p,root,args.token_file)
    host.reviewed(p,root,args.preflight_id if args.action=='local' else read(root/'preflight.json')['preflight_id'])
    prior()
    if args.action=='local':
        with GpuLease():
            d.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(d)
            ix=dict(state='failed',start=parent.now(),run_id=None,scope=p['criteria'])
            try:
                save(d/'selection.json',s)
                compute(q,s)
                host.write(d,*judge(q,s,True),first=True)
                need(design_fn()[0]==p,'drift')
                ix['state']='completed'
            except BaseException:
                ix.update(error=traceback.format_exc())
                raise
            finally:
                ix.update(end=parent.now(),files=src.inventory(d))
                save(d/'index.json',ix)
    ix=read(d/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(d),'index')
    if args.action=='verify':host.write(d,*judge(q,s,False),first=False)
    print('verified',file_sha(d/'index.json'))
def main(args):
    import p4465_tangent as g,p4465_rank as h
    run_main(args,ROOT,design,g.run,h.score,verify_data,12)
if __name__=='__main__':main(src.arguments())

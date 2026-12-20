"""P4534. One preassigned flower-color contrast per congeneric pair."""
import p4524_base
from p4533_audit import *
R34=R33.parent/'p4534';M34=R34/'pairs';K34=R34/'features';F34=R34/'prediction';E34=R34/'behavior'
S34=R34/'contrast';A34=R34/'assignment';D34=R34/'decompose'
HASH34='47472b3c4d6bf3d832d40ddc1d450d84dd4c33da4ebbed77a17afbbc36faaec0'
SPEC34=dict(
 scope='Qwen3-14B BF16. Exposed P4531 family partition across 1931 species. Two canonical name views and NP/PN flower templates only. Historical substitutions among second names recorded. 78 extra historical and 164 third names not used. Offline, no center, no independent blind, GPU, edit or change to reserve.',
 question='Within one genus can a different-name view anticipate the sign and amplitude of the two plants difference for their specific registered color pair, and which one is misassigned? Distinguish relative order, absolute right answers, dependence on form, and selector competition. P4526 aggregated 11-way and P4533 strong negative predictions are insufficient.',
 freeze='All unordered within family and genus pairs before reading responses. Different colors c,d by registered label order. Same-color null uses that hue vs white (yellow if already white). Remove whole English hue hints before main analysis. Separately mark Latin, substrings, token overlap across the four edges, label strength and ambiguity. Main = different, evaluation, no obvious hue cue and zero exact cross-view token overlap. One vote per genus (mean all eligible pairs); whole-family resampling. No filtering on original success. Report all strata, original errors and minimum 20 genera/10 families for claims.',
 outcome='Color-group 11-vector before output, centered per question. D=(y_ic-y_id)-(y_jc-y_jd), both orders. D>0 favors true assignment but is not sufficient for two correct answers. D residual after separate lexical kernel regressor for each view/order from development only; genus intercept cancels in a pair. Alternative: color words, subwords, intra-genus label imbalance, same-color bias, prompt order. Compare raw and residual. Errors require fixed two-color competition with ties handled separately. First-token success separate.',
 method='Bidirectional cross-name forecasts, development families only. All inputs produce 11-vectors before color axes are applied. No unseen names/states in predictors. Reference query text is used only to define residual truth; cross-predict that residual using leave-family-out dev lexical residuals. Constant, lexical, mean embedding, span12, span20, final position at hs28/34, native heads and product, pooled kernel (primary), visible true output carry and linear control. Equal kernels fixed; ridge=1 normalized Gram, intercept unpenalized. Observed nominal same-name reversal privileged ceiling. No retuning on held results.',
 test='Primary pooled candidate must in BOTH directions reduce residual pair-D MAE vs zero and simple controls by >=5% with paired family 95% lower positive, predict residual sign in both orders and raw wrong-object pattern jointly +5pp vs controls (lower >0). Ties not a sign. Compare support swap and report when relative and true behavior disagree. Negative control same-color. 4000 whole-family draws seed 4475. Failure means no promotion, rescanning or parameter intervention.',
 resource='CPU only 3 threads, <=1200s per stage, new D footprint <=3GiB plus policy reserve. Local data only, no sealed families.')
@lru_cache(None)
def prior34():
    check_write(R34,3*2**30);q=prior33();a=read(R33/'audit.json')
    need(file_sha(R33/'audit.json')==HASH34 and a['parent']==HASH33 and all(file_sha(HERE/k)==h for k,h in a['code'].items())
         and all(check33(R33/k)==h for k,h in a['stages'].items()),'prior')
    return q

def check34(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==HASH34 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan34(q,fn,spec,deps=(),files=()):
    return dict(phase=4534,scope=MODE15,receipt=None,parent=HASH34,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC34,detail=spec,
        inputs={k.name:check34(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4534_base.py',Path(fn).name,'p4533_audit.py','p4533_base.py','p4533_profiles.py','p4531_base.py','p4531_recover.py',*files]})
def stage34(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior34();p=plan34(q,calc.__code__.co_filename,spec,deps,files)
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
    print(parent.now(),root.name,first,len(cases),len(rows),check34(root),flush=True)

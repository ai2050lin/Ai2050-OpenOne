"""P4528: offline, predeclared analysis of the already opened P4527 flower rosters."""
import p4524_base
from p4527_audit import *
R28=R27.parent/'p4528'
F28=R28/'field';D28=R28/'rivals';A28=R28/'attribution';P28=R28/'predict';N28=R28/'normalize';T28=R28/'trace';C28=R28/'color'
H27='23f200e100aaec954abd285f000e998ec0e993396f715e32ec748522b6ca0373'
SPEC28=dict(question='What breaks a unique flower-name match when the comparison set grows, and can the new errors be anticipated with only one query using the original catalog? Separate static spelling, original-unit similarities, popularity offsets and score interactions. Assess whether the native readout span of flower-color tokens matters to lookup and external off-target responses.',
 scope='P4527 observed Qwen3-14B templates 2,4, four views. Old same 155 development reference, no fit to evaluation. A=895, B=428+453, no new subjects. Exposed scores and ranks, not blind confirmation. All CPU local. No center, new inference, weight change or steering. New peak <=4 GiB, 20 GiB reserve, CPU <=1200s per stage.',
 contract='Keep frozen beta, both directions and opposite orders. Ties within 1e-7 count against the diagonal. Reproduce all P4527 895 and 1776 ranks exactly. Determine all non-target violations and strongest added candidate per direction. Conditional on original success, report all 74 including the 20 lost and 54 retained. Also test reverse expansion. Held-family resampling 4000 on species with full catalog fixed, <10 families or <20 positives descriptive. No extrapolation to population or million capacity.',
 allocation='For each of six blocks (lexical aggregate and five fixed sites), add back or remove the bias correction in all 64 subsets. Exact Shapley attribution for four-way unique wins (external scoring only). Separately remove each centered block from the fixed score, rescore all rivals including newly exposed runners up. No choice of new subset. Trace difference with hardest new competitor across 0..40 at all three positions. Compare old and new margins, preserve signed original coordinates, symmetric telescoping on unit states. These are algebraic, not causal effects.',
 forecast='Primary single-query score (best minus second)/(best minus tenth) within original catalog, small predicts loss; flat gives zero. Controls absolute gap and best score. Target is displacement by added candidates among originally unique correct ranks. No target index, reference, other query or expansion data used for forecast. Report each direction separately on A and B. Macro challenge in both directions: AUROC >=.70, whole-family lower >.5 and paired gain >=.05 over absolute gap with lower>0, >=20 positives/10 families each. Species min over four diagnostic only. Finite expansion law exact conditional on known challengers, not a pre-expansion forecast.',
 candidate='Fix each hidden centered dot product at cosine of centered vectors times product of RMS centered norm of same register and order over training roster. Keep lexical terms and frozen beta. Also hidden only and lexical controls. Compare old/new ranks, conflict, same-color and differential-color joint successes. Require >=.05 rate gain vs existing corrected and both lexical baselines with paired family lower>0 on A and union, no loss of old simultaneous behavior+lookup hits, >=20 genera/10 families of strong same and distinct joint pairs, no new selection on held data.',
 color='Direct readout test fixed for all sites. Project centered hidden scores and frozen P4523 selector projections onto the joint span of token differences after final RMS gain, fixed first-token choices. Remove that projection in external scores only; three matched-dimension seeded random controls. Check final grouped differences under ideal arithmetic; no naming or behavior gate inferred. No claim that a late readout is the entire color representation. All editing remains blocked by behavior/identity/guard gates.')
@lru_cache(None)
def prior28():
    check_write(R28,4*2**30)
    q=prior27();p=read(R27/'audit.json')
    need(file_sha(R27/'audit.json')==H27 and all(file_sha(HERE/k)==h for k,h in p['code'].items()),'P4527')
    need(all(check27(R27/k)==h for k,h in p['stages'].items()),'inventory27')
    return q
def check28(root):
    d=root/'local';p=read(root/'offline_plan.json');ix=read(d/'index.json')
    need(ix['state']=='completed' and p['parent']==H27 and ix['plan']==digest(p)==file_sha(root/'offline_plan.json'),'plan')
    need(all(file_sha(HERE/k)==v for k,v in p['code'].items()) and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan28(q,fn,spec,deps=(),code=()):
    return dict(phase=4528,scope=MODE15,receipt=None,spec=SPEC28,detail=spec,snapshot=q['snapshot'],design=q['design'],parent=H27,
        runner=[platform.python_version(),np.__version__,scipy.__version__],inputs={r.name:check28(r)for r in deps},
        code={k:file_sha(HERE/k)for k in ['p4528_base.py',Path(fn).name,'p4527_mechanism.py','p4527_expansion.py','p4527_identity.py','p4527_base.py','p4526_repanel.py',*code]})
def stage28(root,calc,spec,deps=(),code=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior28()
    p=plan28(q,calc.__code__.co_filename,spec,deps,code)
    d,ix=begin16(root,p,first)
    try:
        log=cpu_log(d)if first else lambda *a:None
        log('start',0,1)
        with threadpool_limits(limits=3):
            res,rows,summary=calc(q,log)
            if first:save(d/'conclusion.json',res)
            need(read(d/'conclusion.json')==res,'conclusion')
            csv16(d,'cases.csv',rows,first);csv16(d,'pairs.csv',summary,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(rows),len(summary),check28(root),flush=True)

def panel28(root):return np.load(root/'local/panel.npz')
LABEL28=['spelling']+[k for k,l,p in SITES27]
def ranks28(X):
    return np.stack([rank27(z)for z in X])
def unique28(X):
    D=X.diagonal(axis1=1,axis2=2);A=X.copy();ii=np.arange(len(D[0]));A[:,ii,ii]=-np.inf
    return (D-np.maximum(A.max(1),A.max(2))>1e-7).all(0)
def coeff28():return panel28(M27)['coeff'][METHODS27.index('combined')]
def meta28():
    rows=[r for r in readcsv16(E27)if r['method']=='combined']
    need(len(rows)==1776 and len({r['code']for r in rows})==1776,'rows')
    return rows
def cohorts28():
    return [('A',np.arange(895),np.arange(895,1776)),('B',np.arange(895,1776),np.arange(895))]
def area28(A,ix):return A[:,ix][:,:,ix]
def label28(row,reg):return row['alias'if reg else 'taxon']
def emit28(path,result):
    if not path.exists():save(path,result)
    need(read(path)==result,'readback')

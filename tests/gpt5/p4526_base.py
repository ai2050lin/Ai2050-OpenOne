"""P4526. Same physical states as P4525. Cross-name predictions and external false positives."""
import p4524_base
from p4525_audit import *
import p4514_color as lens14
R26=R25.parent/'p4526';P26=R26/'profile';T26=R26/'trace';F26=R26/'forecast';W26=R26/'warning'
H25='f2d1b963631d07f30097c5db7a4cc335042b4e3daa3fb62fc1b37c0fb6987917'
SPEC26=dict(scope='P4525 observed Qwen3-14B flower data only. CPU reuse, offline, no GPU, no forward pass or intervention. Max 2 GiB new, preserve 20 GiB, <=900s/stage. The 583 species and named examples are exposed. No new blind. English names may be historical aliases. No fruit or non-color inference.',
 question='Is the within-genus 11-color response reproducible under simultaneous changes in name and order, and predictable from one source before the last block? Where does predictive overlap arise? Can an earlier score warn of false positives of the frozen external P4523 product before hs34? No repeated P4523 fitting on old subjects or P4525 calibration of final biases.',
 split='Fixed P4525 held masks. Train 155 species in the intersection with P4516 development families, evaluate 428 other species from 41 families, including disjoint names and disjoint common-name pairs. No reference color, target name, other species or family as runtime input. Mean over source orders and equal genus within-family-cluster evaluation. Permutations within genus only. 4000 paired draws of whole families. Under 20 genera/10 families descriptive. Previously opened. MDE rough 2.802/sqrt(F) at SD1.',
 prediction='Use only one name and one layout per forecast. Predict the opposite layout vector of 11 group logits minus its own hue mean. Within-genus loss is average of pairwise squared differences, not a roster supplied at inference. Primary shared ridge on native answer lens increments up to hs39, name lens increments included; train separately per order and mapping. Fixed cuts 0/5/12/20/27/30/33/34/36/39. One shared slope per block and site across hues. Zero, lexical char and token, name12 linear kernel, raw source score, single source scalar and late lens mean as controls, plus within-genus label rotation in training. Evaluate same-name and switched-name both ways. No fitting on target outputs. R=1-mean loss/mean zero loss. Each crossed direction on held and held disjoint common requires R>.10 lower>0, gain>.05 and lower>0 over scalar and lexical controls, positive gain over rotation. Predicted within-genus reference alignment >.5 and p<.025 in each direction. No progression if any gate fails. P4525 behavior and protection remain separate prerequisites.',
 warning='Peak absolute P4523 product per frozen selector and victim across four questions. Signed projection name12 times a pre-hs34 estimate of answer34. Use earlier layers only. Fixed hs27 primary, hs33 diagnostic. Direct substitution versus discovery-fitted shift and signed ridge on a timeline through cut. No threshold fitting. Include name-only, terminal, lexical and missing-name controls. Report .10 errors, top1, top10, MAE, and identities of worst misses. Require >=.90 precision and recall, >=.90 top10, and positive paired lower bound on MAE gain vs same-cut direct to consider early warning. Conditional on this one victim panel; not a model edit.')
@lru_cache(None)
def prior26():
    check_write(R26,2**31)
    q=prior25();p=read(R25/'audit.json')
    need(file_sha(R25/'audit.json')==H25 and all(file_sha(HERE/k)==h for k,h in p['code'].items()),'parent 25')
    need(all(check25(R25/k)==h for k,h in p['stages'].items()),'P4525 inventory')
    return q
def check26(r):
    plan=read(r/'offline_plan.json');d=r/'local';ix=read(d/'index.json')
    need(ix['state']=='completed' and ix['plan']==file_sha(r/'offline_plan.json')==digest(plan) and plan['parent']==H25,'receipt '+r.name)
    need(all(file_sha(HERE/k)==v for k,v in plan['code'].items()) and src.inventory(d)==ix['files'],'inventory')
    return file_sha(d/'index.json')
def stage26(root,calc,spec,deps=(),code=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior26()
    p=dict(phase=4526,scope=MODE15,receipt=None,spec=SPEC26,detail=spec,snapshot=q['snapshot'],design=q['design'],parent=H25,
        runner=[platform.python_version(),np.__version__,scipy.__version__],inputs={r.name:check26(r)for r in deps},
        code={k:file_sha(HERE/k)for k in ['p4526_base.py',Path(calc.__code__.co_filename).name,'p4514_color.py','p4523_base.py',*code]})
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
    print(parent.now(),root.name,first,len(rows),len(summary),check26(root),flush=True)
def clr26(v):return v-v.mean(-1,keepdims=True)
def data26(q):
    m,u,z,y,w,f,mask=data25(q)
    h=mask['held'];tr=np.flatnonzero(~h).tolist();te=np.flatnonzero(h).tolist()
    need((len(tr),len(te))==(155,428) and not set(f[tr])&set(f[te]) and len(set(f[te]))==41,'split')
    m['y']=y
    indices=dict(development=tr,held=te,heldDisjoint=np.flatnonzero(mask['heldDisjoint']).tolist(),
        clean=np.flatnonzero(h&mask['disjointCommon']).tolist(),strong=np.flatnonzero(h&mask['strong']).tolist(),
        syn=np.flatnonzero(h&mask['syn']).tolist(),common=np.flatnonzero(h&mask['common']).tolist())
    return m,u,clr26(z[:,:,:,:11].astype(float)),y,f,indices
def center26(m,idx,x):
    r=np.zeros_like(x)
    for _,g in bygen17(m,idx):r[g]=x[g]-x[g].mean(0)
    return r
def draws26(m,pairs):
    groups=groups20(m,pairs)
    f=[g[0]for g,_ in groups]
    W=draw14(f);W/=W.sum(1,keepdims=True)
    def run(A):
        X=np.stack([A[ix].mean(0)for _,ix in groups])
        return W@X
    return run,dict(pairs=len(pairs),genera=len(groups),families=len(set(f)))

"""P4523. Local CPU reuse; never loads model weights or contacts a server."""
from p4521_select import *
import scipy, platform
from scipy.special import expit
from scipy.sparse import csr_matrix
from functools import lru_cache

ROOT23=ROOT21.parent/'p4523'
D23=ROOT23/'development'
F23=ROOT23/'forecast'
R23=ROOT23/'risk'
A23=ROOT23/'address'
P21HASH='8075337841c636b52d5bfca442002a5560a7363ab54424cf150ca15596ae509b'
SOURCES=('science','common')
SIMPLE=('zero','length','trigrams','tokens','embedding','hs12','finalV','heads','headControl','nativeZ','sourceScore','sourceScalar')
CAND=('nameHead','nameTimesHead','firstOrder','mixed','anchorSum','anchorBoth','recombined')
SPEC23=dict(
 scope='Retrospective CPU only, offline. P4515-21, Qwen3-14B snapshot and unprompted English flower data only. 1 GiB disk, reserve 20 GiB, 6 GiB RAM estimate, <900s per stage. All cohorts already exposed. No new blind set or weight changes.',
 study='P4521 had one source prompt and individual ridges. Pool the two measured source layouts (1,4) per species and forecast the three other layouts (0,2,3) in the other name. Equal genera then all pairs; centered 11 logsumexp groups. Neither target name nor target answer enters prediction. Fit contrasts within discovery genera, one coefficient per training row per color, shared ridge=1 after discovery feature scaling. Use genus or common last word as truncation control (a different prompt, not a counterfactual manipulation of the part). Flower constant so part-only = zero. No claim of identifying interaction with fruit.',
 method='At the final pre-answer position decompose B34 SiLU(g)*u difference to truncated name: L=da*u0+a0*du, I=da*du. Compare Gram of L, I, mean of separately scaled kernels and L+I; matched identity feature from pooled hs12 and B29 H14/H10, additive kernel vs tensor product. Compare native z, norm-matched pair and label rotation. Select one candidate and one simple baseline per direction by out-of-family CV on discovery only. Estimate power before scoring evaluation. Raw feature Grams double precision, averaged across two layouts first. SourceScore and sourceScalar use the source answer only and are controls.',
 gates='Require both directions R>.10, gain>.05 over CV simple baseline, gain over wrong-congener labels and scalar, positive paired 95% family lower bounds for R and all gains; predicted reference orientations >.5 and beat 4096 genus permutations at .025 in each direction. Do not select on evaluation. Equal genera 4000 family draws. Reference colors used only for scoring. Freeze before scoring. Stop candidate on fail. Under 20 genera/10 families descriptive.',
 risk='External hs34 dual linear probe fixed by P4521, checked against hs27. Predict peak absolute off-target responses on three shifted frames across 453 species from two old frames only, with and without a frame offset estimated on 163 discovery species. Inspect top1/top10, error and absolute gate, no real impact claim. Also test projection away from 163 training backgrounds on 64 targets, 453 held species and 1375 more screen species on old frames. Keep .5 minimum target and .1 maximum absolute leakage, bidirectional. Other read positions, gradients and actual edited behavior not available here.')

@lru_cache(None)
def verify_parent23():
    check_write(ROOT23,2**30)
    need(file_sha(ROOT21/'audit.json')==P21HASH,'audit')
    a=read(ROOT21/'audit.json');q=prior21()
    need(all(file_sha(HERE/k)==v for k,v in a['code'].items()),'P4521 code')
    for k,v in a['stages'].items():
        r=ROOT21/k
        need(check21(r)==v and read(r/'offline_plan.json')['snapshot']==q['snapshot'],'upstream '+k)
    files15(D17,['b34.npz','b29.npz','questions.json'])
    for r in (DG,RD,OD,D16):
        files15(r,['hs27.npy','hs34.npy','scores.npy','questions.json'])
    need(file_sha(F20/'local/panel.npz')==read(F20/'local/index.json')['files']['panel.npz'],'features')
    return q

def index23(r):
    p=read(r/'offline_plan.json');d=r/'local';v=read(d/'index.json')
    need(v['state']=='completed' and v['plan']==file_sha(r/'offline_plan.json')==digest(p) and p['parent']==P21HASH,'plan '+r.name)
    need(all(file_sha(HERE/k)==x for k,x in p['code'].items()),'code '+r.name)
    need(v['files']==src.inventory(d),'inventory '+r.name)
    return file_sha(d/'index.json')

def stage23(r,calc,detail,deps=(),code=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode')
    first=sys.argv[1]=='local'
    print(parent.now(),r.name,'validating local sources',flush=True)
    q=verify_parent23()
    plan=dict(phase=4523,scope=MODE15,receipt=None,parent=P21HASH,snapshot=q['snapshot'],design=q['design'],
        spec=SPEC23,detail=detail,runner=[platform.python_version(),np.__version__,scipy.__version__],
        inputs={k.name:index23(k) for k in deps},code={k:file_sha(HERE/k)for k in ['p4523_base.py',Path(calc.__code__.co_filename).name,*code]})
    d,ix=begin16(r,plan,first);log=cpu_log(d) if first else lambda *a:None
    try:
        log('start',0,1)
        with threadpool_limits(limits=3):
            res,rows,summary=calc(q,log)
            if first:save(d/'conclusion.json',res)
            need(read(d/'conclusion.json')==res,'recompute '+r.name)
            csv16(d,'cases.csv',rows,first);csv16(d,'pairs.csv',summary,first)
        log('end',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),r.name,first,len(rows),len(summary),index23(r),flush=True)

def contrast23(m,idx):
    center=np.zeros((len(idx),len(idx)));groups=bygen17(m,idx)
    for _,members in groups:
        v=[idx.index(i) for i in members];n=len(v)
        need(n>1,'genus power')
        center[np.ix_(v,v)]=(np.eye(n)-1/n)/np.sqrt(n-1)
    return center,len(groups)

def fit23(m,K,Y,tr,te,models,wrong=False):
    # C^T C encodes half the average of all squared pair contrasts per genus.
    C,ng=contrast23(m,tr)
    Z=C@Y[tr];out={};n=len(tr)
    if wrong:Z=Z[peer20(m,tr)]
    trace=lambda k:float(np.trace(C@k[np.ix_(tr,tr)]@C.T))/ng
    normalized={}
    def kernel(t):
        if t in normalized:return normalized[t]
        if t in ('nameHead','anchorBoth'):
            a,b=('hs12','heads') if t=='nameHead' else ('firstOrder','mixed')
            return (kernel(a)+kernel(b))/2
        if t=='nameTimesHead':
            # Center each feature in the training set only before taking its tensor product.
            def centered(z):
                a=kernel(z);v=a[tr].mean(0)
                return a-v[:,None]-v[None,:]+v[tr].mean()
            k=centered('hs12')*centered('heads')
        else:k=K[t]
        normalized[t]=k/max(1.e-20,trace(k))
        return normalized[t]
    for t in models:
        if t=='zero':y=np.zeros((len(te),11))
        elif t=='sourceScalar':
            x=K['scoreVector'];u=C@x[tr]
            y=x[te]*max(0,float((u*Z).sum()/(u*u).sum()))
        else:
            k=kernel(t)
            y=k[np.ix_(te,tr)]@C.T@np.linalg.solve(C@k[np.ix_(tr,tr)]@C.T+np.eye(n),Z)
        need(np.isfinite(y).all(),t)
        out[t]=y
    return out

def errors23(m,idx,truth,forecast):
    # Each target form scores separately; never score only a target average.
    a=pairing21(m,idx);i,j=a.T
    pred=np.stack(list(forecast.values()),-1)
    dx=pred[[idx.index(u) for u in i]]-pred[[idx.index(u) for u in j]]
    d=truth[i]-truth[j]
    den=(d*d).mean((1,2))
    err=((dx[:,None]-d[...,None])**2).mean((1,2))
    return a,np.column_stack([den,err])

def points23(m,pairs,values):
    raw,num=dist21(m,pairs,values)
    return 1-raw[:,1:]/raw[:,:1],num

def unit23(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-15)

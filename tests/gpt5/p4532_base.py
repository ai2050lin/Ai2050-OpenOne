"""P4532, rotating withheld flower names in the exposed P4531 field."""
import p4524_base
from p4531_audit import *
from p4531_competition import fit31,probabilities31
R32=R31.parent/'p4532';M32=R32/'roster';T32=R32/'tokens';S32=R32/'states'
C32=R32/'rotation';F32=R32/'transfer';P32=R32/'protection'
HASH32='1db80e4897be35ffba059c1657803d091a12f2fe08181589295c328b183850ac'
ROLE32=['current','historical','common']
SPEC32=dict(
 scope='Offline Qwen3-14B BF16, only unprompted flower colors, P4531 exposed inputs. Historical aliases frozen by source, no new families, no editing or causal claims. Same 89 development and 75 evaluation target subjects and disjoint families of rivals. No external access, no altered responses.',
 motivation='History alone was absent from enrollment in P4531. Does weakness follow register or exclusion? Rotate A,H,C. First replay original coefficients, both orders of the two enrollment names and both orders of query. Expose the self-copy condition only as an explicit control. Then train without anchor self-matches and test support for aliases, distractors and natural behavior separately.',
 design='Primary folds: remove one full name role across all identities, equal weight per primary role. Rotate current, primary historical, common. Include all other historical aliases only as additional challenges in the H fold. Do not insert test query identity, color, role, index, or taxonomy as features. Evaluate strict ranking per query and cross-query target > all negatives by >1e-7, positive >=.50 and off <=.10. All three rotations must hold. No promotion without full protection and six correct original answers. Same-color pairs need both directions.',
 align='Mean of both directed mean-of-best token cosine scores. Compare h0,h12,h20 raw native coordinates after unit normalize, subtract mean of normalized development enrollment tokens, normalize again. Ablate exact-token edges by masking before maximization. No eligible token gives 0. Retain both order scores. Other controls: whole mean, end, character 2/3-gram, token set, length, joint boundary and terminal.',
 transfer='Fit one symmetric cross-role score on development families only, positive if same identity under the omitted role. Exclude all enrollment prompts from training examples in that fold. Fixed L2 logistic rule and reject softmax, no per-name or per-role calibration. Primary: spelling plus spans and token alignment at 12/20 vs spelling and vs spelling plus pooled spans. Contrast exact-token ablation and h0. No tuning. Report full 8208 stress separately (not out of sample).',
 gate='On evaluation 75, require paired gain >=.05 over both controls and family 95% lower bound >0 on all-primary six cross-name top1 and ordered, including analysis of same genus, low lexical support and two orders. Track collateral on all available non-supports. No new weights until natural behavior and protection gates, strong joint pairs >=20 genera 10 families. Failure: do not move thresholds or reopen reserve.',
 resources='CPU on frozen records only. D: <=3 GiB new data plus policy reserve. 3 threads, 1200s per analysis stage. Reuse raw recovered NPY payload read-only, no CUDA.')
@lru_cache(None)
def prior32():
    check_write(R32,3*2**30);q=prior31();a=read(R31/'audit.json')
    need(file_sha(R31/'audit.json')==HASH32 and all(file_sha(HERE/k)==h for k,h in a['code'].items())
         and all(check31(R31/k)==h for k,h in a['stages'].items()) and raw31()==a['failedCapture']==book(N31)['receipt'],'prior')
    return q
def check32(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==HASH32 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan32(q,fn,spec,deps=(),files=()):
    return dict(phase=4532,scope=MODE15,receipt=None,parent=HASH32,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC32,detail=spec,
        inputs={k.name:check32(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4532_base.py',Path(fn).name,'p4531_audit.py','p4531_static.py','p4531_competition.py','p4531_recover.py','p4531_native.py',*files]})
def stage32(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior32();p=plan32(q,calc.__code__.co_filename,spec,deps,files)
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
    print(parent.now(),root.name,first,len(cases),len(rows),check32(root),flush=True)

def idx32():
    return np.stack([np.arange(6932,7588,4),np.arange(0,328,2),np.arange(6934,7588,4)])[:,:,None]+np.arange(2)
def fold32(m,ids,cols,k,extra=True):
    # only held-out names and external background. Never score anchor self-matches.
    u=idx32()
    base=u[k,ids].ravel()
    add=cols[(cols>=328)&(cols<484)] if extra and k==1 else np.array([],int)
    ext=cols[m['owner'][cols]<0]
    z=np.r_[base,add,ext]
    need(not np.intersect1d(u[np.arange(3)!=k].ravel(),z).size,'support')
    return z
def sim32(X,m):
    y=unit23(X);y=unit23(y-y[eligible31(m)].mean(0))
    return (y[idx32().ravel()]@y.T).reshape(3,164,2,-1).astype(np.float32)

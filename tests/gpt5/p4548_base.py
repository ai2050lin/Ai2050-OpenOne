"""P4548: offline controlled Qwen3-14B B0 projections. Preserve frozen P4543 path and cohort."""
from p4543_resume import *
import p4543_resume as parent
from p4543_effects import cohorts,measure
from p4544_base import masks
import time
SRC43=D
D=BASE/'p4548'
PREV='c6597380e430099d613277d4d2a35ce3466ae41d87254ddc4402b43cb6ed8145'
@lru_cache(None)
def prev():
    require(sha(SRC43/'final.json')==PREV,'P4543')
    ix=read(SRC43/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k in ['formula','rank','replay','frame']:require(parent.verify(k)==ix['success'][k],k)
    require(sha(SRC/'final.json')==parent.PREV and prior.verify('chain')==read(SRC/'final.json')['success']['chain'],'chain')
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,(1152 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC43/'replay/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4548)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4548,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['p4544_base.py','p4544_driver.py']+['p4548_'+k+'.py' for k in ['base',*names]]:
        p['code'][n]=sha(HERE/n)
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'code')
    p['dependencies']={k:verify(k) for k in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial for model',reserveGiB=20,remainingMiB=1152)
    return p
def verify(tag):
    root=D/tag;d=root/'local';ix=read(d/'index.json');p=read(root/'offline_plan.json')
    require(ix['state']=='completed' and ix['plan']==sha(root/'offline_plan.json') and p['parent']==PREV and p['offline']and p['stage']==tag,tag)
    require(ix['files']==files(d) and not check_provenance(ix)and all(sha(HERE/k)==v for k,v in p['code'].items()),'versions '+tag)
    return sha(d/'index.json')
@contextmanager
def write(p):
    with output(D/p['stage'],p) as d:
        yield d
def calc(p,fn):
    if sys.argv[-1]=='local':
        with write(p)as d:fn(d,True)
    else:
        require(sys.argv[-1]=='verify','mode')
        tag=p['stage'];verify(tag)
        require(read(D/tag/'offline_plan.json')==p,'plan drift '+tag)
        with threadpool_limits(limits=3):fn(D/tag/'local',False)
        print(now(),tag,'verified',flush=True)
def gpu(p,fn,*args):
    with write(p)as d,engine.GpuLease():
        os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
        fn(p,d,*args)
def pack(d,name,values,store):
    if store:np.savez(d/name,**values)
    else:
        with np.load(d/name) as f:require(set(f)==set(values)and all(np.array_equal(f[k],a)for k,a in values.items()),name)



ALTS='s210 s484 s639 full haar484 row484 v484 dev484'.split()
ARMS48='F W P restore s210 s484 s639 full haar484 row484 v484 dev484 both484 low484_trueIDs low484_trueAmp context484 contextFull contextWrongK V210 V484 V639 Vrest Vrow Vroll'.split()
SPEC48=dict(scope=SCOPE['scope'],path=SCOPE['question'],seed=4548,arms=ARMS48,
 existing='P4543 preserved paths/alpha/beta. GLM probe full readable space, different pair selection and static gate-row norms only. Here rank sweep in same normalized P4543 inputs, native W-P gate truth and downstream causal effects. First 2996 rows, 4 padding ignored. Check development 766 pairs, test 749 including 382 primary and 276 same-color aliases, old/exposed. No independent generalization.',
 basis='QR of L and R.T, SVD of cores. Compare to original singular spectrum and all 766 normalized changed inputs. Rank curve 210/484/639/full. Controls: seed-4548 random orthonormal input span, random span within rowspace, top right V*gamma, and top output PCA without centering fit to same 766 development pairs (equal genus, position weight within pair). a=input fraction, b=1-relative SSE on frozen M writes. Dev map is output projection, not input orthoprojector. Only isotropic optimum for M is analytic. No semantic optimum claim.',
 local='Predict per-position W-P using donor residual and fixed B0 beta+alpha*V. Anchor recipient native V plus projected normalized difference; full uses native endpoints. both484 truncates both endpoints. Select 256 by abs(predicted product change)*down column norm; scatter into P. trueIDs and trueAmp mix oracle support or values as diagnostic only. Context = exact B0 self, question and nearest previous name-piece only; project difference or use native, wrong K swaps previous name keys only. Conditional forecasts never use true unit IDs. Truth unavailable in previous files recovered by actual B0. All controls F,W,P,restore,full must match replay. Top256 overlap on nonzero prediction only, abstentions score zero coverage. Score energy losses incl omissions and amplitudes on all positions. Distinguish first, later, same following, and later after >=2 earlier name pieces.',
 causal='V210/484/639: donor residual and QK, recipient V plus projected V difference on all changed name tokens. Vrest = donor minus low484, Vrow = random within value row space, Vroll = same length rotated low V difference. P and W exact closed/open endpoints; BF16 rounding. This is V-path intervention, not input rewrite. Same restricted later path. Measure local writes and final native/read R vs W, separate recovery over P, preference and same-color loss.',
 decisions='Descriptive exploration. Main rank 484. Retain as close approximation if paired lower 95% R gain over full >= -.05 on both native and FP32 read orders, gate sparse R and top256 overlap on later changed positions, and paired lower >0 vs row and Haar. For V route require R vs P lower>.5 and complement upper<.5 plus paired lower advantage over Vrow and Vroll for both orders/readouts. Test context against fixed and wrong-K, lower>0 for both orders in hard local and final readouts. Report same-color counts, no edit or fact claim. Equal genera, whole-family bootstrap 4000, seed 4540, unadjusted, no blind inference or upgrading via other ranks.',
 bounds='No new model for algebra. One CUDA replay ~6 min; abort at 3000s. Keep matrix basis, V tables, paired sufficient statistics, signed gate examples, scores and V states. Reserve 20GiB via policy. No other model concurrently.')

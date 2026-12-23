"""P4551: offline controlled Qwen3-14B cross-name competition in implicit flower queries."""
import email.encoders
import p4550_base as parent50
from p4550_base import *
SRC50=D
D=BASE/'p4551'
PREV='fc2a46afa61002c5b8e4b41a935869a70b63db204ac6271e12038fd14c6b078f'
@lru_cache(None)
def prev():
    parent50.prev()
    require(sha(SRC50/'final.json')==PREV,'P4550')
    index=read(SRC50/'final.json')
    for n,s in index['code'].items():require(sha(HERE/n)==s,n)
    for tag,s in index['success'].items():require(parent50.verify(tag)==s,tag)
    require(parent50.verify('contrast')=='538d22c15c8290d0bc6642f7b010712798c39b605d91874d0c98865991d61831','P4550 supplement')
    return index
def protocol(tag,spec,names,uses=()):
    check_write(D,(384 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC50/'native/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4551)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4551,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['lookup_p4549.py']+['p4551_'+k+'.py' for k in ['base',*names]]:
        p['code'][n]=sha(HERE/n)
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'code')
    p['dependencies']={k:verify(k) for k in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial for model',reserveGiB=20,remainingMiB=384)
    return p
def verify(tag):
    root=D/tag;d=root/'local';ix=read(d/'index.json');p=read(root/'offline_plan.json')
    require(ix['state']=='completed' and ix['plan']==sha(root/'offline_plan.json') and p['parent']==PREV and p['offline']and p['stage']==tag,tag)
    require(ix['files']==files(d) and not check_provenance(ix)and all(sha(HERE/k)==v for k,v in p['code'].items()),'versions '+tag)
    return sha(d/'index.json')
@contextmanager
def write(p):
    require(not (D/p['stage']).exists(),'existing stage')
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






def roster():return read(D/'roster/local/inputs.json')
SPEC=dict(scope='P4551. Offline only. Qwen3-14B e73c3664 with full file hashes, P4550 seen implicit flower prompts. Old samples, new structural interventions; no independence/weight editing. No protected set access. P4550 has no matched cue states/donor traces or new conditions. Reuse all 103 pairs. Primary core = old 40 different + 40 same congeneric. Add 24 different + 24 same congeneric equal-length pairs not overlapping old pairs; report separately as pooled equal-length sensitivity. Assay 16 intergenus enriched controls and 7 extras descriptive only.',
  identification='No color label input to intervention. For each pair both orders x target x registers. Block cue reading earlier pieces of itself, preserve self B0..11; compare B0..3,4..7,8..11 only by relative distortion of 11 color scores and frozen cue-terminal QK heads. h12 restore recipient cue from own clean state, keeping affected suffix. Self ceiling control. Rescues from isolated name without list. Delta = h12 normal minus h12 cut, for cue only, anchored first and last, nearest relative index elsewhere. Candidate donors differ by subject only, equal count in both names. Match joint dose across true/wrong by equalizing Frobenius norm to RMS of two donor magnitudes within pair. Try same spelling, alternate name, wrong partner in each. Never infer interpretation from a donor without its mismatch. Missing raw donor states justify replay. Separately restore true K, V or both from clean on cue at B12..23; rescue actual clean MLP output at cue after blocked attention B0..11. Ordered reference with complete natural phrase vs P4550 First/Second, no visible answer.',
  endpoint='Predeclared core balanced by genus with 4000 whole family bootstrap, exploratory no correction. Center 11 native scores per row. Delta = A minus B averaged across mirrored orders. Gain G=1-SSE(restored-clean)/SSE(cut-clean), positive is partial. Also score per prompt and family. Identity requires positive G lower 95%, positive true-wrong G lower both registers on same-color and core, self controls positive, check exact length subset, independent zero-trigram and 124 flags. Attention D=(L_ab,a-L_ab,b-L_ba,a+L_ba,b)/4 on P4549 8 heads vs matched. Compare D squared error recovery, unadjusted cue slots and sign. Distinguish recovery of color contrast from correct answers. Prior same-genus low power; no positive statement on correct use without >10 pairs natural all eight correct across >=5 families, positive correct-case rescue beyond wrong partner and acceptable controls. Single-template ordinal calibration must meet same behavior requirement before routing claims. Arm specificity requires paired differences both ways above zero. One GPU <2400s and 384MiB peak, D reserve 20 GiB. BF16 8x64 right padding. Hash check and P4550 clean/cut replays, close qk and score comparisons. Technical and scientific failures separate.')

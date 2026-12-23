"""P4550: offline controlled Qwen3-14B cross-name competition in implicit flower queries."""
import email.encoders
from p4549_base import *
import p4549_base as old49
from p4549_solo import sets49,group49,meta49,score49,summary49,unit,ROOT31
from p4549_measure import classify
from p4549_rank import uniform,signed
import p4548_base as old48
import p4543_resume as parent
from p4543_effects import cohorts,measure
from p4544_base import masks
import time
SRC49=D
D=BASE/'p4550'
PREV='56a53d897d5a5191d38b09c008720fbe9425d7794e6869e315428b949e89151b'
@lru_cache(None)
def prev():
    old49.prev()
    require(sha(SRC49/'final.json')==PREV,'prior')
    ix=read(SRC49/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k in ['roster','freeze','test','scored','isolated']:require(old49.verify(k)==ix['success'][k],k)
    require(old49.verify('lookup')=='aa678e20875ce5f5883b773c38caa8f29408460b4bcd9450398ddb7a4bf9a7dd','lookup')
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,(384 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC49/'test/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4550)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4550,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['lookup_p4549.py']+['p4550_'+k+'.py' for k in ['base',*names]]:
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





SPEC=dict(scope='P4550 local Qwen3-14B BF16, English implicit flower colors. Exposed P4549 only, old 726 matched congeneric pairs. P4531 original states, no new lockbox. No weight edits, no center. Prior eight heads tested allocation only. Missing Q/K/V, target name integration, full-prefix and target-source interventions require forward. Always report reference strengths and failures. Bootstrap equal genera then whole family 4000 seed 4540 unadjusted, exploratory.',
  source='P4549 mirrored order and target code. Same 8 rows per pair. Use deterministic balanced congeneric subset plus all available congeneric clean single-name-positive matched pairs where at least one register has both colors in both templates. Include cross-genus positive assay controls only from visible 475 with different color and equal individual token counts in each register and both subjects individually correct; separate from congeneric estimates. No claims on sparse positives. Use ordinal First/Second variant with all other text fixed and a target-only check.',
  local='Frozen 8 early heads B17..22 at cue terminal. Candidate log ratio L from native normalized QK and positional rotation. Split by first / internal / last piece and all-minus-last, compare 4-way D sign and per-query selection. Intervene on all intraname links at target or candidates, keeping self. Compare closing target integration B0..11 vs B12..23 vs all vs matched question-prefix links. Report effects conditional on matching and on color. Retain only if mass-preserving or structural controls in both directions and bootstrap evidence agree, no claims of parameter storage.',
  paths='Cut all list keys from first plant through end of pre-cue header including separators to prevent leakage. Two-by-two restore list to cue A and list to suffix B (cue ends before newline). 00 reads target, 10 only via cue, 01 only directly to suffix, 11 native. Cue->suffix disabled must remove cue contrasts by construction. Separate suppression of actual candidate words only, length and header controls. Explicit ordinal cue splits unchanged list vs target. Readout 11 centered groups at final quote, native and head-only FP32. R = 1 - paired SSE on cue contrasts relative to natural vs zero. For retained path lower 95% > .5 in both directions, full vs controls, warn if color sign weak. Do not infer a color address.',
  compute='One serialized CUDA job, 2400s guard, actual estimated data peak <384MiB, reserve 20GiB checked each block. BF16 native 8x64 replay; previous single-name natural states not recaptured. No behavior-tuned choice of heads/layers.')
def panel():
    return read(D/'sample/local/inputs.json')

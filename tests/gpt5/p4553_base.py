"""P4553. Offline Qwen3-14B implicit flower colors only. No center or parameter edits."""
import sys
# Deep lineage of older phase imports on Python 3.14.
sys.setrecursionlimit(max(2800,sys.getrecursionlimit()))
import email.encoders
import p4552_base as p52
from p4552_base import *
from p4551_native import pad,begin,make,native_scores,read8,finish,masked_output,runtime
from p4551_measure import add,deltas
SRC52=D
D=BASE/'p4553'
PREV='adc85509f103a5888d29e333c150095d36aee9c8b8c6920b50176951fe583d4b'
@lru_cache(None)
def prev():
    p52.prev()
    require(sha(SRC52/'final.json')==PREV,'P4552')
    ix=read(SRC52/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k,s in ix['success'].items():require(p52.verify(k)==s,k)
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,(240 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC52/'native/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4553)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4553,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['lookup_p4549.py']+['p4553_'+k+'.py' for k in ['base',*names]]:
        p['code'][n]=sha(HERE/n)
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'code')
    p['dependencies']={k:verify(k) for k in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial for model',reserveGiB=20,remainingMiB=240)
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
SRC24=BASE/'p4524/roster/local'
SOURCE=BASE/'flower_species_colour_v1/congeneric-alias-card/plantlst.txt'
def roster53():return read(D/'material/local/roster.json')
def csv53(stage,name):
    with (D/stage/'local'/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
SPEC53=dict(scope='Only implicit English flower colors. Exposed sources, no re-opening protected families, no model change, archive, center or new training. Frozen P4552 head candidates, P4549 slot odds. Single Qwen3-14B BF16 stream. New combinations of catalogued names, not evidence for unseen taxa or formal blind confirmation.',
 hypothesis='Keeping the target common name unchanged, can the same frozen heads select the right plant against a same-genus competitor in both current and historical name lists, beyond word overlap? Where does the early name signal arise? Use two orders, both subjects, both name lists and no-list checks, group by whole family. Never infer correct color from score fidelity. Require >10 different-color pairs naturally correct in all 8 across >=5 families before asserting reliable color binding.',
 seed=4553,budget='240 MiB GPU stage guard, 96 MiB CPU. 20GiB reserve, no extra models, GPU <=2400s per pass. P4552 stores only aggregates for the new question. Save summary fields with position identities and denominators, samples for arithmetic replay, not a new full activation dump.')

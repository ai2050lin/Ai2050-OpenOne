"""P4549: offline controlled Qwen3-14B cross-name competition in implicit flower queries."""
from p4548_base import *
import p4548_base as old48
import p4543_resume as parent
from p4543_effects import cohorts,measure
from p4544_base import masks
import time
SRC48=D
D=BASE/'p4549'
PREV='6deefb20ef6490776ce04995a2405cc1cfb8826ded40869f754985c5bc484e8c'
@lru_cache(None)
def prev():
    old48.prev()
    require(sha(SRC48/'final.json')==PREV,'P4548')
    ix=read(SRC48/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k in ['scores','joint']:require(old48.verify(k)==ix['success'][k],k)
    require(old48.verify('paired')=='3ac45aa834ac5d451e02d0a9c174d5ecc9851626a85ae0e5af2cea723fdc7c6d','paired')
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,(1096 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC48/'joint/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4549)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4549,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['p4544_base.py','p4544_driver.py']+['p4549_'+k+'.py' for k in ['base',*names]]:
        p['code'][n]=sha(HERE/n)
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'code')
    p['dependencies']={k:verify(k) for k in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial for model',reserveGiB=20,remainingMiB=1096)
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




SPEC49=dict(scope='Qwen3-14B BF16 English whole flower color. P4534 visible congeneric pairs, matched lengths in both registers, no shared name tokens across registers. P4548 reused single-name stimuli do not contain two alternatives. Only this new prompt gets a new forward. Same identity cue in other register, both list orders, both targets, both registers. Same-register repeats are positive controls. No holdout opened. Exposed names, no weight edits, no external calls.',
    assignment='2 registers of list x 2 orders x 2 cues. Compare relative attention log mass at cue terminal, newline and last token, contrast D=(L_AB,A-L_AB,B-L_BA,A+L_BA,B)/4 for log ratio L=slot1/slot2. Capture actual total mass too. Resolve ties as half. Pair D and sign before genus mean, 4000 whole family resamples seed4540. Also strict first-choice both cues both orders and raw behavior. Exclude neither errors nor low masses. Separate both single-name correct and same-color controls. No factual binding unless behavior supports it.',
    freeze='Rank each (block,head,site) on dev only, one site per head. Mean of per-pair signed change in candidate mass (slot1 minus slot2) with order and cue signs, equal genus. Select eight different heads B0..23 with maximum minimum across list registers. Same-block controls nearest in dev total attention among unselected (no replacement). Later B24..39 top eight separate. Compare on all eval and same-color and zero trigram overlap. Require pair assignment accuracy lower>.5 both cross directions on same-color, higher than matched controls, repeat positive control >.75. Test absolute slot choice separately. No selecting after evaluation.',
    causal='Fixed subset up to 128 pairs, genre-balanced, both list orders and both cross-name targets. Intervene in attention between two list spans only at frozen sites. Remove cue-dependent allocation using paired average ratio in current arms. Restore own odds exactly as numerical control. Reverse target odds with paired query, change values at fixed attention, and block matched heads. Report mass, actual magnitude, effect on natural two-query color contrast vs matched block, and raw losses. Require strictly positive family lower for decrease relative to baseline and beyond control for both registers on reference contrasts AND observed contrast alignment before linking this mechanism to reference colors. Report FP32 final and native. No blind confirmation or search among arms.',
    budget='Dev and eval separate serial CUDA passes, ~10 min total. 2400s stop per job. CPU tasks under 4min. GPU telemetry each layer. Main material plus native head measures and summaries, not a raw all-layer dump, <600 MiB. Preserve 20 GiB.')
def cases():
    return read(D/'roster/local/cases.json')
def prep(t,old,net,rows):
    batches=[];pos=[]
    for j in range(0,len(rows),8):
        batch=[dict(ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])),pos=v['pos']) for v in rows[j:j+8]]
        x,mask,rot,k=old.inputs(net,batch)
        batches.append(x);pos.append(k)
    require(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'mask')
    return batches,t.cat(pos),mask,rot

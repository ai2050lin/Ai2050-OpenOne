"""P4552. Offline Qwen3-14B implicit flower colors only. No center or parameter edits."""
import sys
# Deep lineage of older phase imports on Python 3.14.
sys.setrecursionlimit(max(2400,sys.getrecursionlimit()))
import email.encoders
import p4551_base as p51
from p4551_base import *
from p4551_native import pad,begin,make,native_scores,read8,finish,masked_output,runtime
from p4551_measure import add,deltas
SRC51=D
D=BASE/'p4552'
PREV='272af61a5c05836949771f60885bbe67c6a382daee277bbedbf484d3abd1ab89'
@lru_cache(None)
def prev():
    p51.prev()
    require(sha(SRC51/'final.json')==PREV,'P4551')
    ix=read(SRC51/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k,s in ix['success'].items():require(p51.verify(k)==s,k)
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,(240 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC51/'native/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4552)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4552,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['lookup_p4549.py']+['p4552_'+k+'.py' for k in ['base',*names]]:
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







def bench():
    prev0=p51.roster();old=prev0['items']
    pick=list(range(80))+[86]+list(range(87,103))
    return dict(items=[old[i]for i in pick],ix=pick,rows=[v for i in pick for v in prev0['styles']['name'][8*i:8*i+8]])
def groups(items):
    n=len(items);eq=np.array([v['gold'][0]==v['gold'][1]for v in items])
    core=np.arange(n)<80;sub=core&np.array([len(v['names'])==2 and v.get('token',[[[]],[[-1],[-2]]])[1][0][-1]==v.get('token',[[[]],[[-1],[-2]]])[1][1][-1]for v in items])
    require(sub.sum()==72 and eq[sub].sum()==36,'terminal')
    for k,m in dict(core=core,end=sub,endSame=sub&eq,endDiff=sub&~eq,plain=sub&np.array([v['plain']for v in items]),assay=np.arange(n)>=81).items():
        b=[items[j]for j in np.flatnonzero(m)]
        row=dict(group=k,**meta49(b))
        if k=='assay':row.update(genera='',families='')
        yield row,m,None if k=='assay'else group49(b)
SPEC=dict(scope='Qwen3-14B BF16. Implicit flower color. Old P4551 exposed 80 core (72 same last alias, 36 same color) plus example 86 and 16 enriched controls. P4549 separate family dev 144 for native selectors. No locked species, edits, archive or tuning. P4551 stores h12 and final, not block states, K,V, gates or new interventions. Replay natural and block B0-3 closures exact. One local CUDA pass, 8x64 right padded, 2400s guard. Peak planned 240 MiB. Save BF16 anchors, logit groups, QK, native scores and selectors; not full fields.',
  dev='Before any evaluated intervention in each block, rank 40 heads and native MLP products by impact of locally closing within-name earlier edges on native clean inputs at cue terminal. Metric squared head projection change via O Gram and squared product difference times squared down-column norm. Whole genus equal-weight mean then minimum across registers. Rescue top 4 heads compared with per-head closest mean earlier-name mass among nonselected, report residual mismatch. 256 MLP units vs 256 disjoint high natural product*down-norm baseline. No color labels.',
  arms='C blocks all within-cue earlier keys B0..3, self retained. b0..3 cut only one block and contiguous pairs. last/inside cut only terminal or other targets. M/gate/up restore true MLP, activated gate or up at all cue positions under C each block. M0..3 restore only that block. endM,preM partition targets. wrongM restores opposite subject. H/Hctrl,unit/amp restore selected heads before O and product before down. V0 swaps earlier cue values of the opposite name while preserving actual QK; K0 analog at fixed V; KV0 both. Terminal query only, B0. For shared endings KV must reconstruct opposite terminal, approximation by V alone tested. Other positions kept clean.',
  effect='R=1- sum(w*sq(Delta_arm-Delta_F))/sum(w*sq(Delta_C-Delta_F)), w equal genus. Delta two subjects centered 11 logits after averaging mirror orders. Also h12 terminal and D of frozen 8 vs 8. Accuracy native top group, all 8 separately. Conditions: require both directions and same-color with whole-family bootstrap 4000 lower >0 for rescue and over matched control. Lower>.5 for strong recovery. Blocks localize only if excess damage vs others >0 lower on same-end alias and other register. Correct binding claims still need >10 congeneric different-color natural all 8 correct over >=5 families. Exposed exploratory; no multiple-testing claim. No guessing that good score recovery equals correct behavior.')

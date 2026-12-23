"""P4561. Offline Qwen3-14B implicit flower colors only. No center or parameter edits."""
import sys
# Deep lineage of older phase imports on Python 3.14.
sys.setrecursionlimit(max(4000,sys.getrecursionlimit()))
import email.encoders
import p4560_base as p60
import p4559_base as p59
import p4558_base as p58
import p4557_base as p57
import p4556_base as p56
from p4556_base import *
from p4551_native import pad,begin,make,native_scores,read8,finish,masked_output,runtime
from p4551_measure import add,deltas
SRC56=D
D=BASE/'p4561'
SRC57=p57.D
SRC58=p58.D
SRC59=p59.D
SRC60=p60.D
PREV='a59cfe05bd99d42e4b9bcc9f4790aa02a1767335918d08797b624c8975015e62'
SUPP='28f154aa8af526c74b627838549de939d70f34abb71dc19b20102b46cd9dd12c'
@lru_cache(None)
def prev():
    p60.prev()
    require(p60.verify('fixed')==SUPP,'stable')
    require(sha(SRC60/'final.json')==PREV,'P4560')
    ix=read(SRC60/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k,s in ix['success'].items():require(p60.verify(k)==s,k)
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,int(spec.get('budgetMiB',128))*2**20)
    ix=prev()
    base=read(SRC60/'early/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4561)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4561,design=spec,parent=PREV,supplement=SUPP,provenance=v)
    p['code'].update(ix['code'])
    for n in ['lookup_p4549.py']+['p4561_'+k+'.py' for k in ['base',*names]]:
        p['code'][n]=sha(HERE/n)
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'code')
    p['dependencies']={k:verify(k) for k in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial for model',reserveGiB=20,remainingMiB=int(spec.get("budgetMiB",128)))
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

def entry(d):
    import torch as t,psutil,p4440_order as old
    from p4469_cuda import memory
    old.t=t;old.shared=memory;t.manual_seed(4561);t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False;start=time.monotonic()
    require(psutil.virtual_memory().available>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    def log(label,i,n):
        sec=time.monotonic()-start
        msg=(f'{now()} {label} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={memory()} peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as file:print(msg,file=file,flush=True)
        require(sec<3600 and t.cuda.mem_get_info()[0]>2**30 and psutil.virtual_memory().available>2**30,'resources')
        check_write(d,128*2**20)
    old.log=log;log('start',0,1)
    save(d/'runtime.json',dict(runtime=runtime.runtime_identity(),machine=t.cuda.get_device_name(),plan=sha(d.parent/'offline_plan.json'),
        receipt=None,offline=True,seed=4561,shared='IDXGIAdapter3 non-local',reserve_mib=128))
    return t,old,log




from p4553_natural import packed
from p4549_material import tri,choose
from collections import Counter
from p4556_internal import edges,positions
from p4556_identification import sets,calculate
from p4556_early import labels
from p4556_internal import maskset
from p4558_base import project,readname,source,propagate,packpos,compute
from p4559_base import freeze,thaw
from p4549_solo import group49,meta49,score49
from collections import defaultdict
from itertools import combinations
SPEC=dict(scope='P4561 Qwen3-14B BF16 on local CUDA, English implicit flower color only. No contact, no weights, no extra tasks. Prior4 panel 334 selected, 51 families. P4559 prior-exposed, no blind claim. Two alternative names (including historical) and flower/leaf focus, 1336 prompts in original order. Never include answers in prompt. Opposite-register identity not guaranteed. Whole-family bootstrap 4000, equal genus, pointwise. F natural. E = P4560 cut B0..7. P4561 manipulates individual heads on name queries, old E used only where explicitly indicated. 260 F four-correct owners, 1060 same-hue genus pairs of which 853 F-perfect. Four prior different pairs (only 2 F-perfect sharing SAAI), descriptive. Analyze errors separately. Device leases serial, 3600s per job and cumulative <3h.')
def field(stage,base='field'):return np.load(D/stage/'local'/(base+'.npz'))
def table(stage,name):
    with (D/stage/'local'/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
@lru_cache(None)
def bank():
    doc=read(SRC59/'roster/local/bank.json')
    a=[v for v in doc['subjects']if v['source']>=0]
    ix=p59.field('readout','pairs')['idx'].reshape(-1)
    rows=[doc['rows'][i]for i in ix]
    require(len(a)==334 and len(rows)==1336 and all(r['owner']==j//4 and r['form']==j//2%2 and r['frame']==j%2 for j,r in enumerate(rows)),'order')
    return a,rows,ix
def baseline():return p59.field('retest')['score'][bank()[2],:2]
def nowcase():
    return p59.field('readout','pairs'),p59.field('identity','lookup'),p59.field('stable','checks')
def report(d,store,tables):
    for k,b in tables.items():check41(d,k+'.csv',b,store)


from p4560_measure import records
def kernel():return p60.field('kernel')
def orig():return p60.field('early')['score']
def gallery(l):return np.load(SRC60/'early/local'/('pool'+str(l)+'.npy'),mmap_mode='r')[:,0]
def oldpairs():
    k=kernel();sub=bank()[0]
    ids=p60.field('edge')['use']
    return set(np.unique(np.stack([k['u'][ids],k['v'][ids]])).tolist())
def ranks():
    h=p60.table('edgecheck','heads')
    res={}
    for l in (0,2):
        q=sorted([r for r in h if int(r['block'])==l and r['arm']=='peerV'],key=lambda r:-float(r['share']))
        res[l]=[int(r['head'])for r in q]
    require(res[0][:4]==[14,10,18,12]and res[2][:4]==[19,16,15,28],'nominations')
    return res
def inputs():
    a,r,_=bank()
    require(all(v['pos'][4]==18 and v['pos'][-1]<38 for v in r)and len(a)==334,'prefix')
    return a,r

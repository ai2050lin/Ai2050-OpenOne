"""P4555. Offline Qwen3-14B implicit flower colors only. No center or parameter edits."""
import sys
# Deep lineage of older phase imports on Python 3.14.
sys.setrecursionlimit(max(4000,sys.getrecursionlimit()))
import email.encoders
import p4554_base as p54
from p4554_base import *
from p4551_native import pad,begin,make,native_scores,read8,finish,masked_output,runtime
from p4551_measure import add,deltas
SRC54=D
D=BASE/'p4555'
PREV='0b5a94fedbbfc4733ef3b2c9ee5b933f2668b935223ab60b64bb50e8df95a0d0'
@lru_cache(None)
def prev():
    p54.prev()
    require(sha(SRC54/'final.json')==PREV,'P4554')
    ix=read(SRC54/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k,s in ix['success'].items():require(p54.verify(k)==s,k)
    require(p54.verify("contrast")=="9d5f8a88fa6a4c314633a28f33686ae4d616c73fb63950218cdd62ba60de6fef","supplement")
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,(128 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC54/'routes/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4555)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4555,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['lookup_p4549.py']+['p4555_'+k+'.py' for k in ['base',*names]]:
        p['code'][n]=sha(HERE/n)
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'code')
    p['dependencies']={k:verify(k) for k in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial for model',reserveGiB=20,remainingMiB=128)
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
    old.t=t;old.shared=memory;t.manual_seed(4555);t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False;start=time.monotonic()
    require(psutil.virtual_memory().available>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    def log(label,i,n):
        sec=time.monotonic()-start
        msg=(f'{now()} {label} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={memory()} peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as file:print(msg,file=file,flush=True)
        require(sec<2400 and t.cuda.mem_get_info()[0]>2**30 and psutil.virtual_memory().available>2**30,'resources')
        check_write(d,128*2**20)
    old.log=log;log('start',0,1)
    save(d/'runtime.json',dict(runtime=runtime.runtime_identity(),machine=t.cuda.get_device_name(),plan=sha(d.parent/'offline_plan.json'),
        receipt=None,offline=True,seed=4555,shared='IDXGIAdapter3 non-local',reserve_mib=128))
    return t,old,log




from p4553_natural import packed
from p4549_material import tri,choose
from collections import Counter
SPEC=dict(scope='P4555 offline only. P4553/4 plant codes and frozen snapshot Qwen3-14B BF16. English implicit flower color only. No center or credential use, no archive, no held-out opening or weight edits. Existing species, new cue turns and contexts. Cluster intervals exploratory, no independent replication. GPU serial, 2400s per run, 128 MiB additional disk guard. Use natural pooled summaries rather than storing complete fields.',
    primary='A/B same genus: fixed list in third form, two orders, both subjects in each of two other cue forms. No lookups by gold or position. Separate same-color, different-color, token lengths, form and genus; compare cross-register directions. All results conditional on this cohort. No correct binding claim without at least 10 same-genus different-color pairs across 5 families naturally correct all 8 and positive paired causal effect beyond controls in both directions.',
    analysis='Equal genera, bootstrap 4000 whole families, small strata descriptive. Fixed family partitions; no optimization with evaluation data. Strict aliases: both owner epithets change without shared trigram, no common vs either scientific trigram or token across both owners. Control mixed length and Latin stem overlap.')
def table(stage,name):
    with (D/stage/'local'/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def field(stage,base='field'):return np.load(D/stage/'local'/(base+'.npz'))
def panel():return read(D/'panel/local/panel.json')
def score55(t,net,h,log):
    # identical unembedding shape to P4553 solo, not a flattened multi-arm GEMM
    items=[]
    for j,x in enumerate(h.unbind(1)):
        items.append(native_scores(t,net,x.contiguous()[:,None],log if j==0 else lambda *args:None)[:,0])
    return np.stack(items,1)

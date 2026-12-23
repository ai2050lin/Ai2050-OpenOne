"""P4556. Offline Qwen3-14B implicit flower colors only. No center or parameter edits."""
import sys
# Deep lineage of older phase imports on Python 3.14.
sys.setrecursionlimit(max(4000,sys.getrecursionlimit()))
import email.encoders
import p4555_base as p55
from p4555_base import *
from p4551_native import pad,begin,make,native_scores,read8,finish,masked_output,runtime
from p4551_measure import add,deltas
SRC55=D
D=BASE/'p4556'
PREV='103ce51397b09e7ce0d0f9e1c4ed1e1aaa1849922fc387140eef02312e9b2764'
@lru_cache(None)
def prev():
    p55.prev()
    require(sha(SRC55/'final.json')==PREV,'P4555')
    ix=read(SRC55/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k,s in ix['success'].items():require(p55.verify(k)==s,k)
    require(p55.verify('robust')=='d777f760158c96489e9f5915d9de01bcea93dc0fccae2a52d74418b4c0d77948'and p55.verify('candidates')=='f90e1886f063a308c49b2682e1f642a74cc3ee50e7168be6b5586969808e5060','supplement')
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,(128 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC55/'dose/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4556)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4556,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['lookup_p4549.py']+['p4556_'+k+'.py' for k in ['base',*names]]:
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
    old.t=t;old.shared=memory;t.manual_seed(4556);t.set_float32_matmul_precision('highest')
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
        receipt=None,offline=True,seed=4556,shared='IDXGIAdapter3 non-local',reserve_mib=128))
    return t,old,log




from p4553_natural import packed
from p4549_material import tri,choose
from collections import Counter
SPEC=dict(scope="Qwen3-14B BF16. English single-step implicit flower color only, no credentials, archive, network, held fields, new labels or weight changes. Serial CUDA <=3600s per run, max 2h50 total, 128MiB write check with 20 GiB reserve. Save native score rows and sufficient Gram matrices in place of large hidden dumps. Old exposed species. Same-machine descriptive, no claim of independent blind evidence.",
    primary="Name-internal attention prior keys, B0..15. At hs16 mean normalized whole-name contrast vs embedding. Predict higher binary matching for F than cut in old and additional disjoint families, and cut loss above same-cardinality prefix mask. Assess raw uncentered and within-genus centered nearest retrieval separately for genera >=4, exclude paired self labels during feature selection, both directions and opposite prefixes. Paired 4000 whole family percentiles, equal genus. Baseline top color behavior first; signatures on wrong items are output effects only. Need positive lower bound on matching loss, above control loss, passing multiway in both directions and behavior for identity mechanism claim. Repeat analyses descriptive, no best-layer substitution. No new genome or language tests.")
def data():return read(D/'material/local/inputs.json')
def table(stage,name):
    with (D/stage/'local'/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def field(stage,base='field'):return np.load(D/stage/'local'/(base+'.npz'))
def score56(t,net,h,log):
    return np.stack([native_scores(t,net,x.contiguous()[:,None],log if j==0 else lambda *args:None)[:,0]for j,x in enumerate(h.unbind(1))],1)

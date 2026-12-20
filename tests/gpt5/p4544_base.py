"""P4544. Offline inheritance and a fixed causal position decomposition."""
from p4543_resume import *
import p4543_resume as parent
from p4543_effects import cohorts,measure
SRC43=D
D=BASE/'p4544'
PREV='c6597380e430099d613277d4d2a35ce3466ae41d87254ddc4402b43cb6ed8145'
@lru_cache(None)
def prev():
    require(sha(SRC43/'final.json')==PREV,'parent')
    ix=read(SRC43/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k in ['replay','heads','frame','rank']:require(parent.verify(k)==ix['success'][k],k)
    require(sha(SRC/'final.json')==parent.PREV and prior.verify('chain')==read(SRC/'final.json')['success']['chain'],'chain')
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,2**31 if spec.get('cuda') else 128*2**20)
    ix=prev()
    base=read(SRC43/'frame/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4544)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4544,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for k in ['base',*names]:
        n='p4544_'+k+'.py';p['code'][n]=sha(HERE/n)
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'code')
    p['dependencies']={k:verify(k) for k in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial if GPU',reserveGiB=20,gpuPeakGiB=2)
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


SCOPE44=dict(scope=SCOPE['scope'],path='W swaps earlier name embeddings only. F original. The terminal name token is unchanged through B3, can read modified sources B4..11. After B11 only that terminal representation changes on the way to its V edges at B28/H6 and B30/H5 to the final position. Final readout is 11 centered first-token color scores, native BF16 and FP32 read. No full-model claim.',
 split='First difference A, subsequent different B, and identical C strictly after A, all before terminal. Equal-length same-genus pairs. Controls before A have identical causal prefixes. Pair directions averaged then equal genus and 4000 family draws, seed 4540. Paired tests are on exposed diagnostic data. No blind data or persistent edit.')
def masks(diff,same):
    r=np.arange(64)[None];first=diff.argmax(1)[:,None]
    a=diff&(r==first);b=diff&~a;c=same&(r>first)
    require(np.all(a.sum(1)==1) and np.array_equal((a|b),diff),'split')
    return a,b,c

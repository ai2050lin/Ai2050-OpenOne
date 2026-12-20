"""P4545. Name-terminal causal routes and cross-register tests, offline only."""
from p4544_base import *
import p4544_base as parent44
from p4541_source import layout
SRC44=D
D=BASE/'p4545'
PREV='726a550d0a8f1b549dc84601bd6fc6e3ac49dd83b01c4c527130f3b61cffb2f7'
@lru_cache(None)
def prev():
    require(sha(SRC44/'final.json')==PREV,'parent')
    ix=read(SRC44/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k in ['routes','predict','rebuild','regen','length']:require(parent44.verify(k)==ix['success'][k],k)
    require(sha(SRC/'final.json')==parent.PREV and prior.verify('chain')==read(SRC/'final.json')['success']['chain'],'chain')
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,1152*2**20 if spec.get('cuda') else 32*2**20)
    ix=prev()
    base=read(SRC44/'routes/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4545)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4545,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for k in ['base',*names]:
        n='p4545_'+k+'.py';p['code'][n]=sha(HERE/n)
    require(all(sha(HERE/k)==v for k,v in p['code'].items()),'code')
    p['dependencies']={k:verify(k) for k in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial if GPU',reserveGiB=20,diskStartMiB=1152)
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



SCOPE45=dict(scope='Local Qwen3-14B BF16. English implicit whole-flower colors, P4540 exposed data only; no edits, no lockbox. Dev 766 NP2 pairs of disjoint families. P4541 extended aligned-length 413 different + 313 same congeneric pairs, both registers, orders and directions, no padding. Same-last-token old 382+276 aliases primary, scientific diagnostic. Broader test only among pairs with before-end variation in both registers; unchanged prefixes are negative controls even if last token differs.',
 path='Only name terminal query reads altered earlier name K,V, B4..11 inclusive (B11 closes the hs12 window; B4..10 separately). Own Q,K,V evolve; shorter prefixes are natural donor states by causal visibility. From hs12 only terminal state changes before V at B28/H6 and B30/H5 reaches final token. Prior W when last tokens equal, F baseline. No other positions modified. Color scores 11 logsumexp groups centered. R=1-SSE vs W over no-change SSE. Family bootstrap 4000 seed4540 equal genus after pair-direction average. Post hoc panels, intervals unadjusted.')
def roster45():
    X=fields('eval');m=X['meta']
    ix,_,_,_,st,en,tk=layout(X);ix=ix[:5808]
    ids=m['qid'][ix];tok=tk[ix];start=st[ix];end=en[ix]
    u,j=np.unique(ix,return_inverse=True)
    peer=np.arange(len(ix))^1
    diff=tok!=tok[peer];r=np.arange(64)
    before=diff&(r[None,:]<end[:,None]);same=~diff[np.arange(len(ix)),end]
    require(np.array_equal(end,end[peer]) and np.all((tok[peer]==tok)|((r>=start[:,None])&(r<=end[:,None]))),'pairs')
    require(np.all(m['subject'][ix].reshape(-1,4,2)==m['subject'][ix].reshape(-1,4,2)[:,:1]),'cross names')
    require(not set(split()[1])&set(m['family'][ix]),'dev separation')
    z=np.load(SRC/'chain/local/chain.npz')
    require(np.array_equal(np.flatnonzero(same),z['raw'][:-4]) and np.array_equal(ix[same],z['ix'][:-4]),'P4542')
    return X,ix,u,j,ids,start,end,tok,before,same

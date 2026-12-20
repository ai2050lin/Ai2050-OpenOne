"""P4542. Offline, Qwen3-14B English flower-color diagnostics only."""
import p4541_base as hist
from p4541_early import roster,engine,prepare,read8,native_scores,pad
from p4541_base import *
from p4541_trace import checked_states
D=BASE/'p4542'
PREV='0983ba41a5f7b4729845443eaa44f31795726986016eda3c0c15c600e224a3db'
SEED=4542
@lru_cache(None)
def prev():
    check_write(D,6*2**30)
    require(sha(DIR/'audit.json')==PREV,'P4541')
    ix=read(DIR/'audit.json')
    for n,h in ix['code'].items():require(sha(HERE/n)==h,n)
    for k in ['source','windows','early','law','epochs','impact_fixed']:
        require(stage(k)==ix['success'][k],k)
    return ix
def protocol(tag,spec,names,uses=()):
    prev()
    base=hist.plan(spec,[])
    p={**base,'phase':4542,'parent':PREV,'stage':tag}
    p['provenance']['seed']=SEED
    p['code'].update(prev()['code'])
    for name in ['base',*names]:
        n='p4542_'+name+'.py';p['code'][n]=sha(HERE/n)
    p['dependencies']={name:verify(name)for name in uses}
    p['environment']=dict(archive=False,query=False,held=False,weight_change=False,device='CUDA serial if GPU',diskGiB=6)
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
def split():
    p,q,m=meta();U=m['U'];last=np.array([r['ids'][r['pos'][0]]for r in q]);length=np.array([r['pos'][0]+1-r['start']for r in q])
    A,B=m['pair'][m['scope_devClean']].T
    primary=U[A,1,0];other=U[B,1,0]
    fit=(last[primary]==last[other])&(length[primary]==length[other])
    pair=np.stack([primary[fit],other[fit]],axis=1)
    f=m['family'][A[fit]];g=m['gen'][A[fit]]
    require(len(pair)==766 and not set(f)&set(m['family'][~m['dev']]),'family separation')
    return pair,f,g
def oldstates(ids,l):
    origin=np.load(source(4531,'material','panel.npz'))['origin']
    a=engine.fetch30(origin,l)
    require(hashlib.sha256(a.tobytes()).hexdigest()==checked_states()[l],'hidden state '+str(l))
    return a[ids,0]
def descriptors(ids):
    q=meta()[1];a=np.array([q[i]['start']for i in ids]);b=np.array([q[i]['pos'][0]for i in ids])
    tokens=np.array([q[i]['ids']+[0]*(64-len(q[i]['ids']))for i in ids])
    peer=np.arange(len(ids))^1
    mask=(np.arange(64)>=a[:,None])&(np.arange(64)<b[:,None])
    diff=tokens!=tokens[peer]
    require(np.array_equal(a,a[peer]) and np.array_equal(b,b[peer]) and not (diff&~mask).any(),'only pre-end name changes')
    require((diff.sum(1)>0).all(),'unambiguous pair')
    return b,diff,mask&~diff,tokens
def layout42():
    X=fields('eval');m=X['meta'];raw,ix,u,j,e=roster(X)
    ids=m['qid'][ix];end,changed,same,tok=descriptors(ids)
    require(np.array_equal(end,e)and len(ids)==3000 and np.array_equal(raw[-4:],raw[:4]),'roster')
    return X,raw,ix,u,j,ids,end,changed,same,tok

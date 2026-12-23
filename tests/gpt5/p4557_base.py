"""P4557. Offline Qwen3-14B implicit flower colors only. No center or parameter edits."""
import sys
# Deep lineage of older phase imports on Python 3.14.
sys.setrecursionlimit(max(4000,sys.getrecursionlimit()))
import email.encoders
import p4556_base as p56
from p4556_base import *
from p4551_native import pad,begin,make,native_scores,read8,finish,masked_output,runtime
from p4551_measure import add,deltas
SRC56=D
D=BASE/'p4557'
PREV='fe922c3d9200d44882e9b76874560afe3641a10a015d6200f4c95c67c95d7eb8'
@lru_cache(None)
def prev():
    p56.prev()
    require(sha(SRC56/'final.json')==PREV,'P4556')
    ix=read(SRC56/'final.json')
    for k,h in ix['code'].items():require(sha(HERE/k)==h,k)
    for k,s in ix['success'].items():require(p56.verify(k)==s,k)
    return ix
def protocol(tag,spec,names,uses=()):
    check_write(D,(128 if spec.get('cuda')else 96)*2**20)
    ix=prev()
    base=read(SRC56/'internal/offline_plan.json')
    require(base['software']==[sys.version,np.__version__] and base['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4557)
    require(not check_provenance(dict(provenance=v)),'provenance')
    p={key:base[key] for key in ['software','snapshot','choices','code','offline','receipt']}
    p.update(stage=tag,phase=4557,design=spec,parent=PREV,provenance=v)
    p['code'].update(ix['code'])
    for n in ['lookup_p4549.py']+['p4557_'+k+'.py' for k in ['base',*names]]:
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
    old.t=t;old.shared=memory;t.manual_seed(4557);t.set_float32_matmul_precision('highest')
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
        receipt=None,offline=True,seed=4557,shared='IDXGIAdapter3 non-local',reserve_mib=128))
    return t,old,log




from p4553_natural import packed
from p4549_material import tri,choose
from collections import Counter
from p4556_internal import edges,positions
from p4556_identification import sets,calculate
from p4556_early import labels
SPEC=dict(scope="P4557 local-only Qwen3-14B BF16 English implicit flower colors. No queries, credentials, registration or weight updates. GPU serial, 3600s per stage, combined cap below 3h. Keep native scores where relevant, matched geometry and response statistics rather than full hidden states. Same-machine, exposed P4556 cases; no blind tests. Primary 289 pairs 246 species and comparison 67 pairs 100 species from separate families (comparison only different colors). Same plants used in multiple pairs. Equal genus, 4000 whole-family bootstrap pointwise intervals. Read out after entire name; diagnostic only, no autonomous identity claim unless behavior correct and across-forms, multiway, causal and control criteria all met. Original behavior among different-color pairs never passes all eight questions, do not assert correct binding.")
def doc():return p56.data()
def field(stage,base='field'):return np.load(D/stage/'local'/(base+'.npz'))
def table(stage,name):
    with (D/stage/'local'/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def gram(t,blocks,arms,d):
    frame=edges(d);a,b=t.tensor(frame.T,device='cuda')
    ids=t.tensor([r['ids']for r in d['pairs']],device='cuda')
    S=[];G=[]
    for j in range(arms):
        vals=t.cat([(r[0][j].float()*r[1][:,:,None]).sum(1)for r in blocks])
        u=t.nn.functional.normalize(vals,dim=1)
        v=u.reshape(-1,4,5120)
        z=v[ids[:,0]]-v[ids[:,1]]
        S.append(t.nn.functional.cosine_similarity(z[:,::2],z[:,1::2],dim=-1))
        G.append((u@u.T).reshape(-1,4,len(v),4).transpose(1,2)[a,b])
    return dict(edges=frame,sim=t.stack(S).cpu().numpy(),gram=t.stack(G).cpu().numpy())
def verify_geo(measures,limits,src='internal'):
    base=p56.field(src)
    for j,k in limits:
        for key in ['gram','sim']:
            ref=base['gram16'][k,0] if key=='gram'else base['sim'][k]
            v=measures[key][j]
            require(np.allclose(v,ref,atol=2e-5,rtol=0),str((j,k,key,'replay',np.max(abs(v-ref)))))
def makeblocks(t,net,old,mat):
    batches,m,rot=packed(t,net,old,mat['rows'])
    buf=[]
    for j,(x,k,_)in enumerate(batches):
        w=max(r['pos'][6]for r in mat['rows'][8*j:8*j+8])
        buf.append([[x[:,:w].contiguous()],positions(t,k,w)[0],k])
    return buf,m,rot
def finish56(t,layer,post):return post+layer.mlp(layer.post_attention_layernorm(post))
def project(out,layer):return layer.self_attn.o_proj(out.transpose(1,2).reshape(8,64,5120))
def simdata(mat,inputs,idx):
    groups=np.array([r['genus']for r in mat['subjects']])
    return calculate(inputs['gram'][idx].astype(float),inputs['edges'],np.array([v['ids']for v in mat['pairs']]),groups)

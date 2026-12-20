"""P4543. Direct causal tests of source self-reading and B0 MLP computation in the P4542 route."""
from p4542_base import *
import p4542_base as prior
from p4542_input import energy,edge8
from p4541_early import terminal
SRC=D
D=BASE/'p4543'
PREV='d6d40765731728b8dfd7414b03e27dec36ee92f85d19c7581e5d52cc6b0ce509'
SEED=4543
@lru_cache(None)
def prev():
    check_write(D,6*2**30)
    require(sha(SRC/'final.json')==PREV,'P4542')
    ix=read(SRC/'final.json')
    for n,h in ix['code'].items():require(sha(HERE/n)==h,n)
    for k in ['chain','blocks','endpoint','rank','preference','direction','transfer']:
        require(prior.verify(k)==ix['success'][k],k)
    return ix
def protocol(tag,spec,names,uses=()):
    prev()
    base=hist.plan(spec,[])
    p={**base,'phase':4543,'parent':PREV,'stage':tag}
    p['provenance']['seed']=SEED
    p['code'].update(prev()['code'])
    for name in ['base',*names]:
        n='p4543_'+name+'.py';p['code'][n]=sha(HERE/n)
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

ARMS='F W P restore self previous gate up fixed256 random256 active256 oracle256 pred256 pred2048 predFull oracle2048 dropPred dropOracle wrong256 embed256 bestUnit dropFixed fixed2048 pred64'.split()
SCOPE=dict(scope='Qwen3-14B offline BF16 English whole flower color. Reuse P4542 exact paired causal path. Old exposed data, no new holdout, no edits. Train on 766 dev pairs of 25 disjoint families, evaluate 382 primary alias pairs and 276 same reference alias pairs, two directions and two orders. Scientific 56 and 35 secondary. 2996 real rows only.',
 question='Which streams from B0 imply the donor name effect W minus F through only name-terminal V at B28/H6 and B30/H5? W donor name prefix, P donor embedding Q,K with recipient V on B0 source positions. Restore replaces P MLP output with W output. Self lets only same-position V change vs P, previous only strictly earlier V. All subsequent writes live. Gate only and up only on P exchange one MLP factor, holding the other at P. The same late diagnostic cannot prove true color knowledge.',
 discovery='Development NP2 only. Fit alpha (diagonal attention) and earlier weighted vector beta per head, averaged across changed positions within each recipient then genus equal. Freeze 256 and 2048 static units ranked by average signed true down-column projection of zW-zP on mW-mP, normalized per pair. Controls natural rms activation and random subset disjoint from static top256. No final color for selection.',
 prediction='Use only embeddings, fixed V/O and feedforward weights and learned global alpha,beta. Estimate zD from ED+O(beta+alpha*VD), zP from ED+O(beta+alpha*VR). Dynamic score abs(predicted difference) times down-column norm, per token; same input tokens predict zero. Add estimated differences to P hidden units before down. Compare true conditional displacements with same or oracle support. Simpler embedding-only MLP baseline from ED vs ER directly. Wrong pairing permutes source unit identities by fixed offset. All variants matched by unit count, not necessarily output norm. Whole hidden truth as ceiling. Complement controls withhold exact differences on selected supports. Measure natural reconstruction, effect recovery and harms separately.',
 tests='F W P restore must match P4542 hs12, V28/30, hs40 and native scores exactly. 11 centered color groups R=1-SSE/energy relative to no change; secondary gains and residual recovery relative to P, family bootstrap 4000 seed4540 equal genus both recipients averaged. Both orders and native/read-FP32, self vs previous, gate vs up: prefer one only when its R lower>.5 and complement upper<.5. Retain pred256 if R lower>.5 and paired lower gain vs P, random, fixed, embed, wrong and amplitude >0. Other sizes exploratory. True-patch removal tests not evidence of address. Guard same-color damage, preference vs labels, no extrapolation to correctness or million. Fixed exemplar 1010/4458, 1011/4459.',
 arms=ARMS)
def dev():
    a,f,g=split();ids=a.ravel()
    _,inv,n=np.unique(g,return_counts=True,return_inverse=True)
    w=np.repeat(.5/n[inv]/len(n),2)
    return np.r_[ids,ids[:4]],np.r_[w,np.zeros(4)]
def parts(t,net,layer,x,mask,rot):
    q,k,v=net.qkv(layer,x,rot);sa=layer.self_attn;mlp=layer.mlp
    h=t.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=sa.scaling)
    p=t.nn.functional.scaled_dot_product_attention(q,k,v[t.arange(8,device=x.device)^1],attn_mask=mask,scale=sa.scaling)
    def op(H):return sa.o_proj(H.transpose(1,2).contiguous().view(8,64,5120))
    def calc(y):
        a=layer.post_attention_layernorm(y)
        g=mlp.act_fn(mlp.gate_proj(a));u=mlp.up_proj(a);z=g*u
        return g,u,z,mlp.down_proj(z)
    return q,k,v,h,p,op,calc
def diagonal(t,q,k,mask,sa):
    s=(q.float()@k.float().transpose(-1,-2))*sa.scaling
    return t.softmax(s.masked_fill(~mask,-t.inf),-1).diagonal(dim1=-2,dim2=-1)

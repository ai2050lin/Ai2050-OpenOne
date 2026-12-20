"""P4433. Layer-streamed BF16 natural reads and explicitly separate causal experiments."""
import ctypes, json, math, os, sys, time
from ctypes import wintypes
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from deploy.storage_policy import check_write
from deploy.test_archive_client import ROOT, save, file_sha
from shared.dist_protocol.mechanism_trace import GpuLease

os.environ.update(OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
START=time.monotonic()
WORK=Path(os.environ['AI2050_TEST_WORK_DIR'])
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_CACHE_PATH=str(WORK/'tmp'/'cuda'))
def shared():
    if os.name!='nt':return None
    q=ctypes.c_void_p(); c=ctypes.c_void_p()
    pdh=ctypes.WinDLL('pdh')
    if pdh.PdhOpenQueryW(None,0,ctypes.byref(q)):return None
    try:
        if pdh.PdhAddEnglishCounterW(q,r'\GPU Process Memory(*)\Shared Usage',0,ctypes.byref(c)):return None
        if pdh.PdhCollectQueryData(q):return None
        n=wintypes.DWORD();count=wintypes.DWORD()
        pdh.PdhGetFormattedCounterArrayW(c,0x400,ctypes.byref(n),ctypes.byref(count),None)
        if not n.value:return None
        buf=ctypes.create_string_buffer(n.value)
        if pdh.PdhGetFormattedCounterArrayW(c,0x400,ctypes.byref(n),ctypes.byref(count),buf):return None
        class Value(ctypes.Structure):_fields_=[('status',wintypes.DWORD),('value',ctypes.c_int64)]
        class Item(ctypes.Structure):_fields_=[('name',wintypes.LPWSTR),('v',Value)]
        arr=ctypes.cast(buf,ctypes.POINTER(Item))
        return round(sum(arr[i].v.value for i in range(count.value)
                         if arr[i].name.startswith('pid_'+str(os.getpid())+'_') and arr[i].v.status in (0,1))/2**20,1)
    finally:pdh.PdhCloseQuery(q)

def log(step,i,n):
    elapsed=time.monotonic()-START
    used=t.cuda.memory_allocated()/2**20
    print(f'{step} {i}/{n} elapsed={elapsed:.1f}s ETA={elapsed*(n-i)/max(i,1):.1f}s '
          f'allocated_MiB={used:.0f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.0f} shared_MiB={shared()}',flush=True)
    if elapsed>4800:raise TimeoutError('GPU budget')
    check_write(WORK,768*2**20)

class Stream:
    def __init__(self,snapshot):
        from transformers import AutoConfig,AutoModelForCausalLM
        folder=ROOT/'models/hf'/snapshot['model']
        self.folder=folder
        for i,(k,v) in enumerate(snapshot['hashes'].items()):
            assert file_sha(folder/k)==v,k
            if k.endswith('safetensors'):log('hash',i+1,len(snapshot['hashes']))
        cfg=AutoConfig.from_pretrained(folder,local_files_only=True)
        self.gem=cfg.model_type=='gemma3'
        if self.gem:cfg=cfg.text_config
        with t.device('meta'):
            self.net=AutoModelForCausalLM.from_config(cfg,dtype=t.bfloat16,attn_implementation='sdpa').eval()
        if self.gem:
            from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding as Rope, apply_rotary_pos_emb
            assert cfg.sliding_window>=1024 and not cfg.final_logit_softcapping
        elif cfg.model_type=='glm':
            from transformers.models.glm.modeling_glm import GlmRotaryEmbedding as Rope,apply_rotary_pos_emb
        elif cfg.model_type=='qwen3':
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as Rope,apply_rotary_pos_emb
        else:raise ValueError(cfg.model_type)
        self.cfg=cfg; self.rot=Rope(config=cfg).cuda()
        self.rotate=apply_rotary_pos_emb
        self.layers=self.net.model.layers
        self.width=cfg.hidden_size
        self.H=cfg.num_attention_heads
        self.G=self.H//cfg.num_key_value_heads
        self.index=json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
        self.load('model.embed_tokens')
        if self.gem:
            emb=self.net.model.embed_tokens
            emb._buffers['embed_scale']=t.tensor(float(emb.scalar_embed_scale),device='cuda')
        self.load('model.norm')
        if 'lm_head.weight' in self.index:self.load('lm_head')
        else:
            assert cfg.tie_word_embeddings
            self.net.lm_head.weight=self.net.model.embed_tokens.weight
    def rope(self,x,pos):
        if not self.gem:return self.rot(x,pos)
        assert int(pos.max())<self.cfg.sliding_window
        return {k:self.rot(x,pos,layer_type=k) for k in set(self.cfg.layer_types)}
    def load(self,name):
        from safetensors import safe_open
        mod=self.net.get_submodule(name)
        state={}
        for k in mod.state_dict():
            key=('language_model.' if self.gem else '')+name+'.'+k
            with safe_open(self.folder/self.index[key],framework='pt',device='cpu') as f:
                x=f.get_tensor(key)
                assert x.dtype==t.bfloat16
                state[k]=x.cuda()
        mod.load_state_dict(state,strict=True,assign=True)
        return mod
    @contextmanager
    def block(self,i):
        layer=self.load(f'model.layers.{i}')
        try:yield layer
        finally:layer.to_empty(device='meta')
    def logits(self,h):
        return self.net.lm_head(self.net.model.norm(h))
    def qkv(self,layer,x,angles):
        a=layer.self_attn
        h=layer.input_layernorm(x)
        shape=(*h.shape[:2],-1,256 if self.gem else 128)
        q=a.q_proj(h).view(shape); k=a.k_proj(h).view(shape)
        if hasattr(a,'q_norm'):q,k=a.q_norm(q),a.k_norm(k)
        if self.gem:angles=angles[a.layer_type]
        q,k=self.rotate(q.transpose(1,2),k.transpose(1,2),*angles)
        return q,k.repeat_interleave(self.G,1),a.v_proj(h).view(shape).transpose(1,2).repeat_interleave(self.G,1)

def bits(x):return x.detach().contiguous().view(t.uint16).cpu().numpy().copy()

def inputs(engine,cases):
    n=len(cases); W=((max(len(r['ids']) for r in cases)+7)//8)*8
    ids=t.full((n,W),int(engine.cfg.pad_token_id or 0),dtype=t.long)
    positions=[]
    for j,r in enumerate(cases):
        tok=r['ids']; ids[j,-len(tok):]=t.tensor(tok)
        positions.append([p+W-len(tok) for p in r['pos']])
    pad=W-t.tensor([len(r['ids']) for r in cases],device='cuda')
    valid=t.arange(W,device='cuda')[None,:]>=pad[:,None]
    pos=(valid.long().cumsum(1)-1).clamp(min=0)
    mask=valid[:,None,None,:]&t.ones(W,W,dtype=t.bool,device='cuda').tril()
    h=engine.net.model.embed_tokens(ids.cuda())
    return h,mask,engine.rope(h,pos),t.tensor(positions,device='cuda')

def apply(layer,x,m,rot):
    if isinstance(rot,dict):rot=rot[layer.self_attn.layer_type]
    return layer(x,attention_mask=m,position_embeddings=rot,use_cache=False)


def tree(group):
    # Prefix trie. A node sees exactly itself and its ancestors, once per prefix.
    ids=[];parent=[];depth=[];links={};loc=[]
    for row in group:
        u=-1;path=[]
        for pos,v in enumerate(row['ids']):
            if (u,v) not in links:
                links[u,v]=len(ids)
                ids.append(v);parent.append(u);depth.append(pos)
            u=links[u,v];path.append(u)
        loc.append([path[j] for j in row['pos']])
    w=len(ids);mask=np.eye(w,dtype=bool)
    for i,j in enumerate(parent):
        if j>=0:mask[i]|=mask[j]
    assert np.array_equal(mask.sum(1),np.array(depth)+1)
    for r,line in zip(group,loc):
        assert np.array_equal(np.asarray(ids)[mask[line[-1]]],r['ids'])
    return ids,depth,mask,loc

def makebatch(e,rows):
    n=len(rows);w=(max(len(r[0]) for r in rows)+7)//8*8
    ids=np.zeros((n,w),np.int64);pos=np.zeros_like(ids)
    mask=np.zeros((n,w,w),bool)
    for i,(a,p,m,l) in enumerate(rows):
        s=len(a);ids[i,:s]=a;pos[i,:s]=p;mask[i,:s,:s]=m
        mask[i,s:,0]=True
    h=e.net.model.embed_tokens(t.from_numpy(ids).cuda())
    return [h,t.from_numpy(mask[:,None]).cuda(),e.rope(h,t.from_numpy(pos).cuda()),t.tensor([r[3] for r in rows],device='cuda')]
def gather(x,l):
    return x[t.arange(len(x),device=x.device).view(-1,*([1]*(l.ndim-1))),l]
def branches(z):
    ids,depth,m,l=tree(z);w=len(ids)
    masks=[m.copy() for _ in range(4)]
    # Block visibility from every descendant, including tokens of the second instruction.
    for q in (3,6):
        left,word,end=l[q][3:6]
        after=m[:,end].copy();after[end]=False
        names=m[word]&~m[left]
        tail=m[end]&~m[word]
        assert names.any() and tail.any() and after.any()
        for k,hidden in [(1,tail),(2,names),(3,names|tail)]:
            masks[k][np.ix_(after,hidden)]=False
    for k,mask in enumerate(masks):
        assert (mask<=m).all() and mask.diagonal().all()
        if k==3:
            for x,y in [(3,6),(9,15),(12,18)]:
                for j in range(3):
                    a,b=l[x+j][-1],l[y+j][-1]
                    assert np.array_equal(np.asarray(ids)[mask[a]],np.asarray(ids)[mask[b]])
                    assert np.array_equal(np.asarray(depth)[mask[a]],np.asarray(depth)[mask[b]])
    return [(ids,depth,u,l) for u in masks]
def scores(e,x,ci):
    out=[]
    for p in range(0,len(x),96):
        b=e.logits(x[p:p+96]).float()
        v,i=b.topk(2,1)
        out.append(t.cat([b[:,ci],i,v],dim=1).cpu().numpy())
    return np.concatenate(out)
def capture(e,rows,cfg):
    n=len(rows)//21;L=len(e.layers)
    trees=[branch for i in range(n) for branch in branches(rows[21*i:21*i+21])]
    bat=[makebatch(e,trees[i:i+16]) for i in range(0,len(trees),16)]
    del trees
    ix=np.array([21*i+j for i in np.linspace(0,n-1,8,dtype=int) for j in (0,3,7,10,14,17)])
    ref,m0,a0,l0=inputs(e,[rows[k] for k in ix])
    saved={};xtrain={};trace=[];paths=[]
    def take(i):
        # First-only prefixes do not expose a second command, questions or answers.
        if i in [0,L//2,3*L//4,L]:
            def collect(x,l):
                index=t.stack([l[::4,0,3],l[::4,3,5],l[::4,6,5]],dim=1)
                return gather(x[::4],index)
            state=t.cat([collect(B[0],B[-1]) for B in bat])
            xtrain['before'+str(i)]=state[:,0:1].expand(-1,2,-1).float().cpu().numpy()
            xtrain['first'+str(i)]=state[:,1:].float().cpu().numpy()
            saved['early'+str(i)]=bits(state[:6])
        # First held-out item, both first commands with same second and same queried role.
        b=bat[16*8//4]
        loc=b[-1][0]
        idx=t.stack([loc[0,3],loc[3,5],loc[6,5],loc[12,6],loc[18,6],loc[12,7],loc[18,7]])
        trace.append(bits(b[0][0,idx]))
    take(0)
    for i in range(L):
        with e.block(i) as b:
            ref=apply(b,ref,m0,a0)
            for B in bat:
                x,m,a,l=B
                if i==cfg['head'][0]:
                    q,k,_=e.qkv(b,x,a)
                    j=cfg['head'][1];sub=gather(q[:,j],l[:,:,-1])
                    src=gather(k[:,j],l[:,0,:3])
                    paths.append(((sub.float()@src.float().transpose(-1,-2))*b.self_attn.scaling).cpu().numpy())
                B[0]=apply(b,x,m,a)
            take(i+1)
            if i%2==0 or i==L-1:log('layers',i+1,L)
    last=t.cat([gather(x,l[:,:,-1]) for x,m,a,l in bat]).reshape(n,4,21,-1)
    del bat
    v=last[:,0].reshape(n*21,-1)[ix]
    rel=float((v.float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
    f=scores(e,ref[:,-1],cfg['answers'])
    z=scores(e,last.reshape(-1,e.width),cfg['answers']).reshape(n,4,7,3,8)
    sample=z[:,0].reshape(-1,8)[ix]
    err=float(abs(f[:,:4]-sample[:,:4]).max());agree=float((sample[:,:4].argmax(1)==f[:,:4].argmax(1)).mean())
    # A direct negative control on any residual visibility.
    u=z[:,3,:,:,:4]
    leak=float(abs(u[:,[1,3,4]]-u[:,[2,5,6]]).max())
    route=np.concatenate(paths).reshape(n,4,7,3,3)
    saved.update(trace=np.stack(trace),flat=f,ix=ix,scores=z,source=route)
    meta=dict(model=e.folder.name,anchor_rel=rel,anchor_max=err,anchor_agreement=agree,
        anchor_pass=rel<.03 and err<=.75 and agree>=.95 and leak<=.75,masked_max=leak)
    return xtrain,z,route,saved,meta

def fit(xtrain,z,gold,f):
    # Two possible first instructions; stop, follow by S, or follow by T. Different future/query heads.
    n=len(f)
    ind=np.array([[1,3,4],[2,5,6]])
    y=gold[:,ind].reshape(n*2,9)
    logits=z[:,0,ind,:,:4].reshape(n*2,9,4)
    one=np.eye(4,dtype='f4')[y]
    target=np.concatenate([one,logits-logits.mean(-1,keepdims=True)],-1).reshape(n*2,-1)
    train=np.repeat(f=='disc',2)
    results={};keep={}
    for k,x in xtrain.items():
        X=x.reshape(n*2,-1)
        X=X/np.maximum(1e-7,np.linalg.norm(X,axis=1,keepdims=True))
        X=X-X[train].mean(0)
        cross=X@X[train].T
        mu=target[train].mean(0)
        W=np.linalg.solve(cross[train]+.1*np.eye(train.sum()),target[train]-mu)
        pred=(cross@W+mu).reshape(n,2,3,3,8)
        keep[k]=pred.astype('f4')
        results[k]={}
        for s in ['confirm','lock']:
            use=f==s
            true=y.reshape(n,2,3,3)[use]
            true_score=logits.reshape(n,2,3,3,4)[use]
            actual=np.where((true_score==true_score.max(-1,keepdims=True)).sum(-1)==1,true_score.argmax(-1),-1)
            sol=pred[use,:,:,:,:4].argmax(-1)
            model=pred[use,:,:,:,4:].argmax(-1)
            results[k][s]=dict(truth=[float((sol[:,:,a]==true[:,:,a]).mean()) for a in [0,slice(1,3)]],
                behavior=[float((model[:,:,a]==actual[:,:,a]).mean()) for a in [0,slice(1,3)]],
                joint=float((sol==true).all((1,2,3)).mean()))
    return results,keep
def summarize(rows,z,route,cfg):
    n=len(rows)//21;g=rows[::21]
    y=np.array([r['gold'] for r in rows]).reshape(n,7,3)
    split=np.array([r['split'] for r in g])
    color_idx=np.array([[cfg['colors'].index(v) for v in x['init']] for x in g])
    x=z[...,:4]
    p=np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
    good=p==y[:,None]
    free=(z[...,4]==np.array(cfg['answers'])[y][:,None])&(z[...,6]>z[...,7])
    triples=good.all(-1)
    # Conditional margin between two different correct answers, with future fixed.
    pairs=[(1,2),(3,5),(4,6)]
    def margin(a,b):
        diff=x[:,:,a]-x[:,:,b]
        def val(j):return np.take_along_axis(diff,y[:,None,j,:,None],axis=3)[...,0]
        return ((val(a)-val(b))*.5).mean(2)
    contrast=np.stack([margin(*pair) for pair in pairs],-1)
    joint=np.stack([triples[:,:,a]&triples[:,:,b] for a,b in pairs],-1)
    choice=route.argmax(-1)
    head=color_idx[np.arange(n)[:,None,None,None],choice]
    # Literal, last-command and learned single-step baselines to predict actual decisions.
    empirical=[]
    for u in [0,1,2]:
        r=p[split=='disc',0,u]
        h=(r[:,:,None]==color_idx[split=='disc',None,:]).sum(0)
        empirical.append(h/np.maximum(1,h.sum(-1,keepdims=True)))
    pred=[]
    for a,b in [(1,1),(1,2),(2,1),(2,2)]:
        pred.append(color_idx[:,(empirical[b]@empirical[a]).argmax(1)])
    pred=np.stack(pred,1)
    last=y[:,[1,2,1,2]]
    report={}
    for s in ('disc','confirm','lock'):
        use=split==s
        if not np.any(use):continue
        N=int(use.sum())
        assert N%8==0
        rng=np.random.default_rng(4433)
        indexes=rng.integers(0,N//8,(3000,N//8))
        def ci(v):
            u=v[use].reshape(-1,8).mean(1)
            return [float(u.mean()),*np.quantile(u[indexes].mean(1),[.025,.975]).tolist()]
        tab={}
        for a,key in enumerate(cfg['arms']):
            b=triples[use,a];o=p[use,a];two=o[:,3:]
            M=good[use,a]
            valid=(np.sort(two,axis=2)==np.sort(color_idx[use],axis=1)[:,None]).all(2)
            tab[key]=dict(three=b.sum(0).tolist(),joint=joint[use,a].sum(0).tolist(),
                all12=int(b[:,3:].all(1).sum()),j6=int((b[:,4]&b[:,5]).sum()),
                correct=float(M[:,3:].mean()),single=float(M[:,1:3].mean()),
                free=float(free[use,a,3:].mean()),preserved=int(valid.sum()),
                physical_invariant=float((two[::2]==two[1::2]).mean()),ties=int((two<0).sum()),
                physical_pair=int(b[:,3:].reshape(-1,2,4).all((1,2)).sum()),
                contrast=[ci(contrast[:,a,k]) for k in range(3)],
                head_true=float((head[use,a,3:]==y[use,3:]).mean()),head_match=float((head[use,a,3:]==two).mean()),
                last=float((last[use]==two).mean()),empirical=float((pred[use]==two).mean()),
                identity=float((color_idx[use,None,:]==two).mean()))
        delta=[ci(joint[:,2,k].astype(float)-joint[:,3,k]) for k in range(3)]
        stable=[int(joint[use,2,k].reshape(-1,2).all(1).sum()) for k in range(3)]
        report[s]=dict(n=N,table=tab,delta=delta,stable=stable,
             local_gate=all(v[0]>=.1 and v[1]>0 and j>=.10*(N//2) for v,j in zip(delta[1:],stable[1:])))
    cal=report['disc']
    valid=bool(min(cal['table']['both']['three'][:3])>=.80*cal['n'])
    with open('case_results.jsonl','w',encoding='utf8') as writer:
        for j,r in enumerate(rows):
            a,b=divmod(j,21);op,k=divmod(b,3)
            print(json.dumps(dict(case_id=r['case_id'],gold=r['gold'],pred=p[a,:,op,k].tolist(),
                full=z[a,:,op,k,4].astype(int).tolist(),source=choice[a,:,op,k].tolist()),separators=(',',':')),file=writer)
    return report,valid,contrast,joint
def execute(e,rows,cfg):
    x,z,route,saved,meta=capture(e,rows,cfg)
    report,cal,contrast,joint=summarize(rows,z,route,cfg)
    log('summarized',1,2)
    ridge,forecast=fit(x,z,np.array([r['gold'] for r in rows]).reshape(-1,7,3),np.array([r['split'] for r in rows[::21]]))
    np.savez_compressed('transfer.npz',**saved,**forecast,contrast=contrast,joint=joint)
    gate=cal and meta['anchor_pass'] and all(report[s]['local_gate'] for s in ('confirm','lock'))
    log('saved',2,2)
    return dict(metrics=report,calibrated=cal,gate=gate,ridge=ridge,**meta),['transfer.npz']

def run():
    q=json.loads(Path(os.environ['AI2050_TEST_QUESTIONS']).read_text(encoding='utf8'))
    assert WORK.resolve()==Path.cwd().resolve()
    log('start',0,1)
    e=Stream(q['snapshot']);cfg=q['design']
    t.manual_seed(4433)
    report,extras=execute(e,q['cases'],cfg)
    save(WORK/'conclusion.json',report)
    save(WORK/'artifacts.json',dict(schema='research_test_files.v1',files=[
        dict(path=k,role='native_field' if k.endswith('.npz') else 'derived',retention='important') for k in extras]))
    print(json.dumps(report,ensure_ascii=False)[:800],flush=True)
    log('done',1,1)
if __name__=='__main__':
    import torch as t
    with GpuLease(),t.inference_mode():
        assert t.cuda.is_available() and t.cuda.mem_get_info()[0]>11*2**30
        run()

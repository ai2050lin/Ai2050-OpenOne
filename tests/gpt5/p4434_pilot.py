"""P4434. Layer-streamed BF16 natural reads and explicitly separate causal experiments."""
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
def scores(e,x,ci):
    out=[]
    for p in range(0,len(x),96):
        b=e.logits(x[p:p+96]).float()
        v,i=b.topk(2,1)
        out.append(t.cat([b[:,ci],i,v],dim=1).cpu().numpy())
    return np.concatenate(out)

def winner(x):
    c=x[...,:4]
    return np.where((c==c.max(-1,keepdims=True)).sum(-1)==1,c.argmax(-1),-1)
def anchors(e,ref,last,ci,sample):
    rel=float((last.float()-ref.float()).norm()/ref.float().norm())
    f=scores(e,ref,ci)
    err=float(abs(f[:,:4]-sample[:,:4]).max());agree=float((sample[:,:4].argmax(1)==f[:,:4].argmax(1)).mean())
    return dict(anchor_pass=rel<.03 and err<=.75 and agree>=.95,anchor_rel=rel,anchor_max=err,anchor_agreement=agree),f
def batches(e,trees,bs):
    return [makebatch(e,trees[i:i+bs]) for i in range(0,len(trees),bs)]
def passall(e,rows,bat,cfg,ix,collect=None):
    ref,m0,a0,l0=inputs(e,[rows[k] for k in ix])
    if collect:collect(0,bat)
    for i in range(len(e.layers)):
        with e.block(i) as layer:
            ref=apply(layer,ref,m0,a0)
            for B in bat:B[0]=apply(layer,*B[:3])
            if collect:collect(i+1,bat)
        if i%4==0 or i==len(e.layers)-1:log('layers',i+1,len(e.layers))
    last=t.cat([gather(B[0],B[3][:,:,-1]) for B in bat]).reshape(-1,e.width)
    z=scores(e,last,cfg['answers'])
    meta,f=anchors(e,ref[:,-1],last[ix],cfg['answers'],z[ix])
    return z,meta,dict(ordinary=f,v=bits(last[ix]),ix=ix,score=z)
def summarize(rows,cfg,z):
    p=winner(z)
    y=np.array([x['gold'] for x in rows])
    with open('case_results.jsonl','w',encoding='utf8') as out:
        for i,r in enumerate(rows):
            print(json.dumps(dict(id=r['case_id'],gold=r['gold'],winner=int(p[i]),top=int(z[i,4]))),file=out)
    good=(p==y).reshape(-1,4,5,3)
    free=((z[:,4]==np.array(cfg['answers'])[y])&(z[:,6]>z[:,7])).reshape(good.shape)
    joint=good.all(-1)
    n=len(good);tr=joint.sum(0)
    sel=max(range(4),key=lambda j:(tr[j,:3].min(),tr[j,:3].sum(),-j))
    return dict(n=n,selected=sel,three=tr.tolist(),accuracy=good.mean((0,3)).tolist(),
         j6=joint[:,:,3:].all(-1).sum(0).tolist(),free=free.mean((0,3)).tolist(),
         calibrated=bool(tr[sel,:3].min()>=.8*n))
def execute(e,rows,cfg):
    bat=batches(e,[tree(rows[i:i+15]) for i in range(0,len(rows),15)],12)
    ix=np.linspace(0,len(rows)-1,48,dtype=int)
    z,meta,raw=passall(e,rows,bat,cfg,ix)
    np.savez_compressed('pilot.npz',**raw)
    r=summarize(rows,cfg,z)
    return {**r,**meta,'gate':r['calibrated'] and meta['anchor_pass']},['pilot.npz']

def run():
    q=json.loads(Path(os.environ['AI2050_TEST_QUESTIONS']).read_text(encoding='utf8'))
    assert WORK.resolve()==Path.cwd().resolve()
    log('start',0,1)
    e=Stream(q['snapshot']);cfg=q['design']
    t.manual_seed(4434)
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

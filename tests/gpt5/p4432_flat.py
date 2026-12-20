"""P4432. Layer-streamed BF16 natural reads and explicitly separate causal experiments."""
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
    if elapsed>9600:raise TimeoutError('GPU budget')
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
    n=len(cases); W=88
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


def gather(x,l):
    return x[t.arange(len(x),device=x.device).view(-1,*([1]*(l.ndim-1))),l]
def getscore(e,h,ci):
    scores=[]
    for j in range(0,len(h),128):
        raw=e.logits(h[j:j+128]).float()
        z=t.cat((raw[:,ci],raw.logsumexp(1,keepdim=True),raw.argmax(1,keepdim=True).float()),1)
        scores.append(z.cpu().numpy())
    v=np.concatenate(scores)
    assert np.isfinite(v).all()
    return v
from collections import defaultdict
def forced(z):
    s=z[:,:4]
    return np.where((s==s.max(1,keepdims=True)).sum(1)==1,s.argmax(1),-1)
def truth(rows,cfg):
    return np.array([cfg['colors'].index(r['answer']) for r in rows])

def hierarchical(domain, triple, seed=4432):
    # Equal trials per triple and equal triples per domain in these experiments.
    pairs=sorted(set(zip(domain,triple)))
    unique=sorted(set(domain))
    g=len(unique);rng=np.random.default_rng(seed)
    order=np.array([np.flatnonzero((domain==d)&(triple==j)) for d,j in pairs])
    nd=len(pairs)//g
    assert nd==4 and order.size==len(domain)
    d=rng.integers(0,g,(3000,g,1))
    j=rng.integers(0,nd,(3000,g,nd))
    def boot(x):
        means=np.asarray(x)[order].mean(axis=1)
        return means[(d*nd+j).reshape(3000,-1)].mean(axis=1)
    return boot

def chain_report(rows,z,kl,att,cfg):
    arms=cfg['arms']
    n=len(rows)//12
    y=truth(rows,cfg).reshape(n,12)
    pred=forced(z.reshape(-1,6)).reshape(n,len(arms),12)
    ok=(pred==y[:,None])
    z4=z[:,:,:,:4]
    onehot=np.eye(4,dtype=bool)[y][:,None]
    margin=(onehot*z4).sum(3)-np.where(onehot,-np.inf,z4).max(3)
    core=rows[::12];g=np.array([r['g'] for r in core]);j=np.array([r['j'] for r in core])
    split=np.array([r['split'] for r in core])
    joint=ok[:,:,6:].all(2);single=ok[:,:,:6].all(2)
    metrics={}
    max_sham=float(abs(z4[:,0]-z4[:,1]).max())
    stable=float((pred[:,0]==pred[:,1]).mean())
    assert max_sham<=.75 and stable>=.95
    source=np.array([r['init'].index(r['answer']) for r in rows]).reshape(n,12)
    for s in ['disc','confirm','lock']:
        mask=split==s
        boot=hierarchical(g[mask],j[mask])
        contrasts={}
        tab={}
        for k,key in enumerate(arms):
            def val(x):return float(x[mask,k,6:].mean())
            def interval(x):
                v=x[mask].mean(1)
                return [float(v.mean()),*np.quantile(boot(v),[.025,.975]).tolist()]
            tab[key]=dict(count=int(joint[mask,k].sum()),single=int(single[mask,k].sum()),acc=val(ok),margin=val(margin),kl=val(kl),
                  st=int(ok[mask,k,6:9].all(1).sum()),ts=int(ok[mask,k,9:].all(1).sum()),
                  top=val(z[:,:,:,5]==np.array(cfg['color_ids'])[y][:,None]),
                  flipped=int((pred[mask,k,6:]!=pred[mask,0,6:]).sum()))
            contrasts[key]=interval(margin[:,2,6:]-margin[:,k,6:])
        diff=boot(joint[mask,2])-np.stack([boot(joint[mask,k]) for k in [0,3,4]]).max(0)
        low,high=np.quantile(diff,[.025,.975]).tolist()
        same=bool((pred[mask,0,:6]==pred[mask,2,:6]).all())
        metrics[s]=dict(n=int(mask.sum()),table=tab,margin_vs=contrasts,interval=[low,high],
                        original_source=float((att[mask,6:,:3].argmax(2)==source[mask,6:]).mean()),
                        composed_source=float((att[mask,6:,3:6].argmax(2)==source[mask,6:]).mean()),
                        single_unchanged=same,gate=bool(low>0 and same))
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for i,r in enumerate(rows):
            k,x=divmod(i,12)
            print(json.dumps(dict(case_id=r['case_id'],truth=int(y[k,x]),source=int(source[k,x]),pred=pred[k,:,x].tolist(),
                  margin=margin[k,:,x].tolist(),kl=kl[k,:,x].tolist())),file=f)
    return dict(metrics=metrics,arms=arms,head=cfg['head'],sham_agreement=stable,max_sham=max_sham)

class KV:
    """Capture full native K,V once. Separate continuation per treatment, never share the final token."""
    def __init__(self,branches):
        self.data=None
        self.branches=branches
    def update(self,k,v,layer):
        if self.data is None:
            self.data=(k[:,:,:-1],v[:,:,:-1])
            return k,v
        assert k.shape[2]==1
        return tuple(t.cat([orig.repeat_interleave(self.branches,0),x],dim=2)
                     for orig,x in zip(self.data,(k,v)))

def forward(e,b,B,cfg,i):
    x,mask,angles,loc,branches=B
    A=len(cfg['arms']);R=A-1;N,W,D=x.shape;L,j=cfg['head']
    assert N%12==0 and loc[:,-1].eq(W-1).all()
    def run(h,m,a):
        return b(h,attention_mask=m,position_embeddings=a,use_cache=False,past_key_values=cache)
    cache=KV(R)
    full=run(x,mask,angles)
    source=None;error=None
    if i==L:
        branches=x[:,-1:].repeat_interleave(R,0)
        k0,v0=cache.data
        # Original attention at the independent query. Recover the selected head, including its self key.
        a=b.self_attn
        norm=b.input_layernorm(x)
        q=a.q_norm(a.q_proj(norm).view(N,W,e.H,-1)).transpose(1,2)
        k=a.k_norm(a.k_proj(norm).view(N,W,e.H//e.G,-1)).transpose(1,2)
        q,k=e.rotate(q,k,*angles)
        assert t.equal(k[:,:,:-1],k0)
        v=a.v_proj(norm).view(N,W,e.H//e.G,-1).transpose(1,2)
        assert t.equal(v[:,:,:-1],v0)
        head=j//e.G
        scores=t.einsum('bd,bld->bl',q[:,j,-1].float(),k[:,head].float())*a.scaling
        scores.masked_fill_(~mask[:,0,-1],-t.inf)
        prob=scores.softmax(-1)
        idx=loc[:,:3]
        mass0=prob.gather(-1,idx)
        values=v[:,head].float()
        weighted=t.einsum('bl,bld->bd',prob,values)
        vals=gather(values,idx)
        p=scores.gather(-1,idx).softmax(-1).reshape(-1,12,3)
        s,u=p[:,:3],p[:,3:6]
        seq=t.cat([u@s,s@u],1)
        rev=t.cat([s@u,u@s],1)
        ideal=t.eye(3,device=x.device)[[1,2,0,2,0,1]][None].expand_as(seq)
        alt={'compose':seq,'reverse':rev,'uniform':t.full_like(seq,1/3),'oracle':ideal,'inverse':ideal.roll(3,1)}
        source=t.cat([mass0.reshape(-1,12,3),t.cat([p[:,:6],seq],1),t.cat([p[:,:6],rev],1)],-1).cpu().numpy()
        def adjust(_,args):
            nonlocal error
            z=args[0].clone().view(N,R,e.H,-1)
            real=z[:,0,j].float()
            error=float((real-weighted).norm()/real.norm().clamp_min(1e-8))
            assert error<.035 and t.equal(z[:,0:1].expand_as(z),z)
            for a0,name in enumerate(cfg['arms'][1:]):
                if name=='sham':continue
                if name=='cut':z[:,a0,j]=0
                elif name=='neighbor':
                    ctrl=(j+1)%e.H;oth=z[:,a0,ctrl].float()
                    z[:,a0,ctrl]=(oth-t.nn.functional.normalize(oth,dim=-1)*real.norm(dim=-1,keepdim=True)).to(x.dtype)
                else:
                    delta=-mass0
                    if name!='mute':
                        wanted=t.cat([p[:,:6],alt[name]],1).reshape(-1,3)
                        delta=mass0.sum(-1,keepdim=True)*wanted-mass0
                        delta.reshape(-1,12,3)[:,:6]=0
                    z[:,a0,j]=(real+t.einsum('bs,bsd->bd',delta,vals)).to(x.dtype)
            return (z.reshape_as(args[0]),)
        hook=b.self_attn.o_proj.register_forward_pre_hook(adjust)
    try:
        sub=run(branches,mask[:,:,-1:].repeat_interleave(R,0),tuple(v[:,-1:].repeat_interleave(R,0) for v in angles))
    finally:
        if i==L:hook.remove()
    B[0]=full;B[4]=sub
    return source,error

def stack(B,A):
    x=B[0][:,-1]
    h=x[:,None].expand(-1,A,-1) if B[4] is None else t.cat([x[:,None],B[4].reshape(len(x),A-1,-1)],dim=1)
    return h.reshape(-1,12,A,h.shape[-1]).transpose(1,2)

def execute(e,rows,cfg):
    arms=cfg['arms'];n=len(rows)//12;A=len(arms);step=48
    assert len(rows)%step==0
    ix=[int(i*12+j) for i in np.linspace(0,n-1,8,dtype=int) for j in [0,4,6,8,9,11]]
    ref,rm,rr,rl=inputs(e,[rows[j] for j in ix])
    b=[]
    for j in range(0,len(rows),step):
        batch=list(inputs(e,rows[j:j+step]))+[None]
        assert batch[0].shape==ref.shape
        b.append(batch)
    traces=[];dev=[];anchors=[]
    for i in range(len(e.layers)):
        with e.block(i) as block:
            ref=apply(block,ref,rm,rr)
            for B in b:
                if i<cfg['head'][0]:
                    B[0]=apply(block,B[0],B[1],B[2])
                else:
                    att,d=forward(e,block,B,cfg,i)
                    if att is not None:
                        traces.append(att);dev.append(d)
            k=12*24
            anchors.append(bits(stack(b[k*12//step],A)[0,:,6:]))
            if i%2==0 or i+1==len(e.layers):log('flat',i+1,len(e.layers))
    h=t.cat([stack(B,A) for B in b])
    del b
    rel=float((h[:,0].flatten(0,1)[ix].float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
    flat=getscore(e,ref[:,-1],cfg['color_ids'])
    z=np.stack([getscore(e,h[:,k].flatten(0,1),cfg['color_ids']).reshape(n,12,6) for k in range(A)],axis=1)
    chk=z[:,0].reshape(-1,6)[ix,:4];err=float(abs(chk-flat[:,:4]).max())
    agree=float((chk.argmax(1)==flat[:,:4].argmax(1)).mean())
    kl=[]
    for a in range(0,n,8):
        x=h[a:a+8];r=t.log_softmax(e.logits(x[:,0]).float(),-1);p=r.exp()
        values=[]
        for i in range(A):
            m=t.log_softmax(e.logits(x[:,i]).float(),-1)
            values.append((p*(r-m)).sum(-1).cpu().numpy())
        kl.append(np.stack(values,axis=1))
        if a%128==0:log('kl',a+8,n)
    tkl=np.concatenate(kl);att=np.concatenate(traces)
    np.savez_compressed('query.npz',last=bits(h),fields=np.stack(anchors),anchor_group=12*24,flat=flat,idx=ix)
    np.savez_compressed('effects.npz',attention=att,scores=z,kl=tkl)
    result=chain_report(rows,z,tkl,att,cfg)
    result.update(model=e.folder.name,anchor_pass=rel<.03 and agree>=.95 and err<=.75,anchor_rel=rel,
             anchor_agreement=agree,anchor_max=err,recompose=max(dev))
    return result,['query.npz','effects.npz']

def run():
    q=json.loads(Path(os.environ['AI2050_TEST_QUESTIONS']).read_text(encoding='utf8'))
    assert WORK.resolve()==Path.cwd().resolve()
    log('start',0,1)
    e=Stream(q['snapshot']);cfg=q['design']
    t.manual_seed(4432)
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

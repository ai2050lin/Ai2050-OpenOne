"""P4439 version 2. Answer-form calibration, equal-dose control. Last-query attention and native-unit tests across English and Chinese object names."""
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
    if elapsed>2700:raise TimeoutError('GPU budget')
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


from tools.provenance import provenance
from scipy.stats import binomtest
def truth(x):
    m=x.max(-1,keepdims=True)
    return np.where((x==m).sum(-1)==1,x.argmax(-1),-1)

def vals(e,h,choices):
    pieces=[]
    for start in range(0,len(h),64):
        x=e.logits(h[start:start+64]).float()
        g=t.stack([t.logsumexp(x[:,c],1) for c in choices],1)
        v,i=x.topk(2,1)
        pieces.append(t.cat((g,i,v,t.logsumexp(x,1,keepdims=True)),1).cpu().numpy())
    return np.concatenate(pieces)

def rotate(x):
    w=x.roll(173,-1).clone()
    w[:,::2]*=-1
    return w

def intervene(e,layer,qkv,br,m,rot,span,ix,b,cfg):
    # Last-position queries can only change their own KV entry. Earlier rows are shared.
    B,N,D=br.shape
    r=br.reshape(B*N,1,D)
    q,kl,vl=e.qkv(layer,r,tuple(x[:,-1:,:].repeat(B,1,1) for x in rot))
    _,ko,vo=qkv
    k=t.cat((ko[:,:,:-1,:].repeat(B,1,1,1),kl),2)
    v=t.cat((vo[:,:,:-1,:].repeat(B,1,1,1),vl),2)
    rows=m[:,:,-1:,:].expand(N,40,1,-1)
    mask=rows.unsqueeze(0).expand(B,-1,-1,-1,-1).clone()
    active=[h for l,h in cfg['heads'] if l==b]
    control=[(h+17)%40 for h in active]
    hide=~span[:,None,None,:]
    for name in ('cut','keep','randkeep'):
        mask[ix[name]] &= hide
    for heads,drop,keep in [(active,'drop','keep'),(control,'rand','randkeep')]:
        if heads:
            mask[ix[drop]][:,heads] = rows[:,heads] & hide
            mask[ix[keep]][:,heads] = rows[:,heads]
    z=t.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask.flatten(0,1),dropout_p=0.,scale=128**-.5)
    z=z.squeeze(2).reshape(B,N,40,128)
    snap=z[0,:,active,:].reshape(N,-1) if active else None
    proj=layer.self_attn.o_proj
    original=proj(z.flatten(2))
    after=original.clone()
    energy=[]
    if active:
        # Remove only the selected heads' noun-value contributions with QK and denominator fixed.
        for name in ['vzero','vrot']:
            j=ix[name]
            sub=slice(j*N,(j+1)*N)
            vk=v[sub][:,active].masked_fill(span[:,None,:,None],0)
            zz=t.nn.functional.scaled_dot_product_attention(q[sub][:,active],k[sub][:,active],vk,
                 attn_mask=rows[:,active],dropout_p=0.,scale=128**-.5).squeeze(2)
            alt=z[j].clone()
            alt[:,active]=zz
            changed=proj(alt.flatten(1))
            delta=changed.float()-original[j].float()
            if name=='vzero':
                after[j]=changed
                refnorm=delta.norm(dim=1)
            else:
                # Match actual per-example dose of the deletion arm, not the context-dependent norm of the control.
                base=original[j].float()
                direction=rotate(delta)
                direction=t.where(direction.norm(dim=1,keepdim=True)>0,direction,
                              rotate(after[ix['vzero']].float()-original[ix['vzero']].float()))
                unit=direction/direction.norm(dim=1,keepdim=True).clamp_min(1.e-30)
                scale=refnorm.clone()
                for _ in range(3):
                    after[j]=(base+unit*scale[:,None]).to(br.dtype)
                    scale*=refnorm/(after[j].float()-base).norm(dim=1).clamp_min(1.e-30)
            energy.append(t.stack((refnorm,(after[j].float()-original[j].float()).norm(dim=1)),1))
    post=br+after
    val=layer.post_attention_layernorm(post)
    f=layer.mlp
    mid=f.act_fn(f.gate_proj(val))*f.up_proj(val)
    write=f.down_proj(mid)
    if b==34:
        for name in ['uzero','urot']:
            j=ix[name]
            repl=mid[j].clone()
            repl[:,cfg['units']]=0
            changed=f.down_proj(repl)
            delta=changed.float()-write[j].float()
            write[j]=changed if name=='uzero' else (write[j].float()+rotate(delta)).to(br.dtype)
            energy.append(t.stack((delta.norm(dim=1),(write[j].float()-(changed.float()-delta)).norm(dim=1)),1))
    return post+write,snap,mid[0],energy

def evaluate(e,cases,cfg):
    arms=cfg['arms']
    ix={name:i for i,name in enumerate(arms)}
    N=len(cases)
    groups=[]
    for first in range(0,N,16):
        part=cases[first:first+16]
        h,m,rot,loc=inputs(e,part)
        span=t.zeros((len(h),h.shape[1]),device=h.device,dtype=t.bool)
        for j,row in enumerate(part):
            pad=h.shape[1]-len(row['ids'])
            span[j,[pad+k for k in row['span']]]=True
        assert not span[:,-1].any() and span.any(1).all()
        br=h[:,-1].contiguous().unsqueeze(0).repeat(len(ix),1,1)
        groups.append([h,m,rot,loc,span,br])
    def capture():
        return bits(t.cat([x[t.arange(len(x),device=x.device)[:,None],loc] for x,_,_,loc,_,_ in groups]))
    natural=[capture()]
    series={}; files=[]
    for b in range(40):
        sampled={}
        def add(name,value):
            sampled.setdefault(name,[]).append(bits(value))
        with e.block(b) as layer:
            for G in groups:
                h,m,rot,loc,span,br=G
                qkv=e.qkv(layer,h,rot)
                G[0]=apply(layer,h,m,rot)
                new,snap,mid,energy=intervene(e,layer,qkv,br,m,rot,span,ix,b,cfg)
                G[-1]=new
                if snap is not None:add('head_'+str(b),snap)
                if b==34:add('b34',mid[:,cfg['units']])
                if b==39:add('b39',mid)
                if energy:add('dose_'+str(b),t.stack(energy,1).bfloat16())
                assert t.equal(new[0],new[-1]),('sham',b)
                assert t.isfinite(new).all()
        natural.append(capture())
        for k,v in sampled.items():series[k]=np.concatenate(v)
        if len(natural)>=8 or b==39:
            name='states_%02d.npz'%(b+2-len(natural))
            np.savez_compressed(name,states=np.stack(natural))
            files.append(name);natural=[]
        if b%3==0 or b==39:log('layers',b+1,40)
    h=t.cat([g[0][:,-1] for g in groups])
    br=t.cat([g[-1] for g in groups],1)
    z=np.stack([vals(e,u,cfg['choices']) for u in [h,*br]])
    assert np.array_equal(z[1],z[-1]) and np.isfinite(z).all()
    # A separate vanilla forward over all positions anchors the split last-token computation.
    kls=[]
    for i in range(0,len(h),64):
        x=e.logits(h[i:i+64]).float().log_softmax(1)
        y=e.logits(br[0,i:i+64]).float().log_softmax(1)
        kls.extend((x.exp()*(x-y)).sum(1).cpu().tolist())
    np.savez_compressed('read.npz',**series,scores=z,kl=np.array(kls),final=bits(br))
    files.append('read.npz')
    # Full reconstruction fields retained locally; compact verified source arrays for every planned measurement.
    save(WORK/'local-fields.json',dict(policy='retained on project disk for reuse; not uploaded with compact package',
        local=[dict(name=k,sha256=file_sha(WORK/k),bytes=(WORK/k).stat().st_size) for k in files]))
    np.savez_compressed('primary.npz',**{k:v for k,v in series.items() if k!='b39'},scores=z,kl=np.array(kls))
    files=['primary.npz','local-fields.json']
    return z,files,float(max(kls)),series

def summary(rows,cfg,z,kl,raw):
    labels=['full']+cfg['arms']
    winners=truth(z[:,:,:11])
    gold=np.array([r['gold'] for r in rows])
    hits=winners==gold
    top=(z[:,:,13]>z[:,:,14]) & np.array([[int(x) in cfg['choices'][g] for x,g in zip(arm[:,11],gold)] for arm in z])
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for i,r in enumerate(rows):
            print(json.dumps(dict(case_id=r['case_id'],gold=int(gold[i]),winner=winners[:,i].tolist(),
                top=z[:,i,11].astype(int).tolist(),top_match=top[:,i].tolist(),case_group=r['fid'])),file=f)
    same=float((winners[0]==winners[1]).mean())
    tech=kl<=.02 and same>=.97
    size=cfg['size']
    nf=cfg['frames']
    outcomes={}; calibration=[]
    stats={}
    colors=sum(cfg['choices'],[])
    answered=np.isin(z[:,:,11],colors)&(z[:,:,13]>z[:,:,14])
    for lang in ('en','zh'):
        j=[i for i,row in enumerate(rows) if row['language']==lang and row['purpose']=='whole']
        assert len(j)==nf*size
        a=answered[0,j].reshape(size,nf).sum(0)
        c=top[0,j].reshape(size,nf).sum(0)
        calibration.append((a,c))
        outcomes[lang]=dict(n=size,answered=a.tolist(),correct=c.tolist())
        for typ,h in [('top',top),('group',hits)]:
            both=h[:,j].reshape(len(labels),size,nf).all(-1)
            outcomes[lang][typ]={k:int(v.sum()) for k,v in zip(labels,both)}
            if typ=='top':
                stats[lang]={}
                for arm,alt in [('sham','cut'),('keep','randkeep'),('rand','drop'),('vrot','vzero'),('urot','uzero')]:
                    x,y=[both[labels.index(v)] for v in [arm,alt]]
                    n1,n2=int((x&~y).sum()),int((y&~x).sum())
                    stats[lang][arm+'_'+alt]=dict(net=n1-n2,loss=n1,gain=n2,
                        p=float(binomtest(n1,n1+n2).pvalue) if n1+n2 else 1.)
    valid=[]
    for j in range(nf):
        m=min(a[j] for a,c in calibration)
        g=min(c[j] for a,c in calibration)
        if m>=.65*size and g>=cfg['behavior_floor']*size:valid.append((int(m),int(g),-j))
    selected=sorted([-j for m,g,j in sorted(valid,reverse=True)[:2]])
    dose={}
    for k,v in raw.items():
        if not k.startswith('dose'):continue
        d=t.from_numpy(v[:size*2*nf]).view(t.bfloat16).float().numpy()
        ratio=d[:,1,1]/np.maximum(d[:,0,1],1e-12)
        dose[k]=dict(eligible=int(((d[:,:,0].min(1)>=.01)&(ratio>=.9)&(ratio<=1.1)).sum()),
                     n=len(d),median=float(np.median(ratio)))
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4439,tool='p4439_word'),
              order=labels,tech=tech,behavior=len(selected)==2,selected=selected,max_kl=kl,agreement=same,dose=dose,
              by_language=outcomes,matched=stats,scope=cfg['scope'],primary_valid=tech and len(selected)==2 and cfg['stage']=='main',
              retention='compact scores, pre-O slices, units, control norms and hashes uploaded. Full native files retained on disk.')

def run():
    q=json.loads(Path(os.environ['AI2050_TEST_QUESTIONS']).read_text(encoding='utf8'))
    assert WORK.resolve()==Path.cwd().resolve()
    log('start',0,1);t.manual_seed(4439)
    e=Stream(q['snapshot']);cfg=q['design']
    assert e.cfg.model_type=='qwen3' and e.H==40 and len(e.layers)==40
    z,files,kl,series=evaluate(e,q['cases'],cfg)
    report=summary(q['cases'],cfg,z,kl,series)
    save(WORK/'conclusion.json',report)
    save(WORK/'artifacts.json',dict(schema='research_test_files.v1',files=[
        dict(path=name,role='native_field',retention='important') for name in files]))
    print(json.dumps(report,ensure_ascii=False)[:1150],flush=True)
    log('done',1,1)
if __name__=='__main__':
    import torch as t
    with GpuLease(),t.inference_mode():
        assert t.cuda.is_available() and t.cuda.mem_get_info()[0]>11*2**30
        run()

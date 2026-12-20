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

def repeated(group,A):
    ids,depth,m,loc=tree(group)
    w=len(ids);end=np.array([l[-1] for l in loc]);assert len(set(end))==12 and np.all(m[:,end].sum(0)==1)
    n=w+(A-1)*12
    mask=np.zeros((n,n),dtype=bool);mask[:w,:w]=m
    extra=np.tile(end,A-1);rep=np.arange(w,n)
    mask[rep,:w]=m[extra];mask[rep,extra]=False;mask[rep,rep]=True
    token=np.r_[ids,np.asarray(ids)[extra]]
    levels=np.r_[depth,np.asarray(depth)[extra]]
    out=np.tile(loc,(A,1,1));out[1:,:,-1]=rep.reshape(A-1,12)
    assert np.array_equal(mask.sum(1),levels+1)
    for j in range(12):
        assert np.array_equal(token[mask[out[-1,j,-1]]],group[j]['ids'])
    return token,levels,mask,out
def intervene(e,b,B,cfg):
    x,m,a,l=B;n,w=x.shape[:2];j=cfg['head'][1]
    q,k,v=e.qkv(b,x,a)
    src=l[:,0,0,:3];ends=l[:,:,:,-1]
    logits=(gather(q[:,j],ends[:,0]).float()@k[:,j].float().transpose(-1,-2))*b.self_attn.scaling
    scores=logits.masked_fill(~gather(m[:,0],ends[:,0]),-t.inf)
    prob=scores.softmax(-1)
    att=prob.gather(-1,src[:,None].expand(-1,12,-1))
    p=scores.gather(-1,src[:,None].expand(-1,12,-1)).softmax(-1)
    mass=att.sum(-1,keepdim=True)
    s=p[:,:3];u=p[:,3:6]
    forward=t.cat([u@s,s@u],1)
    reverse=t.cat([s@u,u@s],1)
    ideal=t.eye(3,device=x.device)[[1,2,0,2,0,1]][None].expand(n,-1,-1)
    alts={'compose':forward,'reverse':reverse,'uniform':t.full_like(forward,1/3),
          'oracle':ideal,'inverse':ideal.roll(3,dims=1)}
    for alt in alts.values():assert float((alt.sum(-1)-1).abs().max())<1e-5
    vals=gather(v[:,j],src).float()
    feat=[];ii=t.arange(n,device=x.device)[:,None]
    def apply_mix(_,args):
        z=args[0].clone().view(n,w,e.H,-1)
        original=z[ii,ends[:,0],j].float()
        feat.append(float((prob@v[:,j].float()-original).norm()/original.norm()))
        for a0,name in enumerate(cfg['arms']):
            dest=ends[:,a0]
            if name in ('base','sham'):continue
            if name=='cut':z[ii,dest,j]=0
            elif name=='neighbor':
                ctrl=(j+1)%e.H;v0=z[ii,dest,ctrl].float()
                z[ii,dest,ctrl]=(v0-t.nn.functional.normalize(v0,dim=-1)*original.norm(dim=-1,keepdim=True)).to(x.dtype)
            elif name=='mute':z[ii,dest,j]=(z[ii,dest,j].float()-att@vals).to(x.dtype)
            else:
                delta=(mass[:,6:]*alts[name]-att[:,6:])@vals
                z[ii,dest[:,6:],j]=(z[ii,dest[:,6:],j].float()+delta).to(x.dtype)
        return (z.view(n,w,-1),)
    hook=b.self_attn.o_proj.register_forward_pre_hook(apply_mix)
    try:y=apply(b,x,m,a)
    finally:hook.remove()
    assert max(feat)<.035
    data=t.cat([att, t.cat([p[:,:6],forward],1),t.cat([p[:,:6],reverse],1)],-1)
    return y,data.cpu().numpy(),max(feat)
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

def execute(e,rows,cfg):
    arms=cfg['arms'];n=len(rows)//12;A=len(arms);step=12
    seq=[repeated(rows[i:i+12],A) for i in range(0,len(rows),12)]
    b=[makebatch(e,seq[j:j+step]) for j in range(0,n,step)]
    ix=[int(i*12+j) for i in np.linspace(0,n-1,8,dtype=int) for j in [0,4,6,8,9,11]]
    ref,rm,rr,rl=inputs(e,[rows[j] for j in ix])
    traces=[];dev=[];anchors=[]
    for i in range(len(e.layers)):
        with e.block(i) as block:
            ref=apply(block,ref,rm,rr)
            for B in b:
                if i==cfg['head'][0]:
                    B[0],att,d=intervene(e,block,B,cfg)
                    traces.append(att);dev.append(d)
                else:B[0]=apply(block,B[0],B[1],B[2])
            # Keep the six changed/unchanged view pairs on a fixed held-out flower example, across layers.
            k=12*24
            B=b[k//step];anchors.append(bits(B[0][k%step,B[3][k%step,:,6:,-1]]))
            if i%3==0 or i+1==len(e.layers):log('chain',i+1,len(e.layers))
    h=t.cat([gather(B[0],B[3][:,:,:,-1]) for B in b])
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

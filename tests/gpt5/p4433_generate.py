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
def scores(e,x,ci):
    out=[]
    for p in range(0,len(x),96):
        b=e.logits(x[p:p+96]).float()
        v,i=b.topk(2,1)
        out.append(t.cat([b[:,ci],i,v],dim=1).cpu().numpy())
    return np.concatenate(out)
def flat(e,rows,ci,step):
    batch=[list(inputs(e,[dict(ids=x,pos=[len(x)-1]) for x in rows[i:i+32]])) for i in range(0,len(rows),32)]
    for i in range(len(e.layers)):
        with e.block(i) as layer:
            for B in batch:B[0]=apply(layer,*B[:3])
        if i%8==7:log('greedy'+str(step),i+1,len(e.layers))
    last=t.cat([B[0][:,-1] for B in batch])
    out=[]
    for i in range(0,len(rows),64):
        q=e.logits(last[i:i+64]).float()
        v=q.topk(2,1).values
        out.append(t.cat([q[:,ci],q.argmax(1,keepdim=True),v],dim=1).cpu().numpy())
    return np.concatenate(out),bits(last)

def forward(e,group,ci,stage):
    trees=[tree([dict(ids=x,pos=[len(x)-1]) for x in g]) for g in group]
    bat=[makebatch(e,trees[i:i+12]) for i in range(0,len(group),12)]
    ix=np.linspace(0,len(group)*3-1,48,dtype=int)
    xs=[group[k//3][k%3] for k in ix]
    ref,m0,a0,l0=inputs(e,[dict(ids=x,pos=[len(x)-1]) for x in xs])
    del trees
    for i in range(len(e.layers)):
        with e.block(i) as layer:
            ref=apply(layer,ref,m0,a0)
            for B in bat:B[0]=apply(layer,*B[:3])
        if i%4==3:log(stage,i+1,len(e.layers))
    last=t.cat([gather(B[0],B[-1][:,:,0]) for B in bat]).reshape(-1,e.width)
    del bat
    v=last[ix]
    rel=float((v.float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
    f=scores(e,ref[:,-1],ci)
    z=scores(e,last,ci)
    sample=z[ix]
    err=float(abs(f[:,:4]-sample[:,:4]).max());agree=float((sample[:,:4].argmax(1)==f[:,:4].argmax(1)).mean())
    return z.reshape(-1,3,8),dict(rel=rel,err=err,agree=agree,ok=rel<.03 and err<=.75 and agree>=.95),bits(v),f,ix

def winner(x):
    c=x[...,:4]
    return np.where((c==c.max(-1,keepdims=True)).sum(-1)==1,c.argmax(-1),-1)
def groups(rows,cfg,g,forced):
    todo=[]
    for r,n,h in zip(rows,g.tolist(),forced.tolist()):
        key=cfg['answers']+[cfg['blank']]
        notes=[[key[-1]]*3,n,[key[i] for i in h],[key[i] for i in r['init']],[key[i] for i in r['mid']]]
        todo.append(r['direct'])
        for note in notes:
            assert len(note)==3
            todo.append([r['ids']+note+cfg['stop']+s for s in r['tail']])
    return todo
def summary(rows,cfg,gen,force,z):
    split=np.array([r['split'] for r in rows])
    y=np.array([r['gold'] for r in rows])
    mid=np.array([r['mid'] for r in rows])
    ci=np.asarray(cfg['answers'])
    p=winner(z)
    f=winner(force)
    note=gen[:,:,4].astype(int)
    ok=np.isin(note,ci).all(1)
    hit=(note==ci[mid]).all(1)
    natural=(f==mid).all(1)
    report={}
    for s in ('disc','confirm','lock'):
        use=s==split
        n=int(use.sum())
        assert n%16==0
        both=(p[use]==y[use,None]).reshape(n//2,2,len(cfg['arms']),3).all((1,3))
        full=((z[use,:,:,4]==ci[y[use,None]])&(z[use,:,:,6]>z[use,:,:,7]))
        b=both.reshape(n//16,8,-1).mean(1)
        rng=np.random.default_rng(4433)
        j=rng.integers(0,len(b),(3000,len(b)))
        diff=b[:,2,None]-b[:,[0,1,4]]
        d=np.stack([diff.mean(0),*np.quantile(diff[j].mean(1),[.025,.975],axis=0)],axis=1)
        tab={}
        for i,k in enumerate(cfg['arms']):
            a=p[use,i]==y[use]
            tab[k]=dict(correct=int(a.sum()),triples=int(a.all(1).sum()),joint=int(both[:,i].sum()),
               free=int(full[:,i].sum()),free_joint=int(full[:,i].reshape(-1,6).all(1).sum()))
        report[s]=dict(n=n,well=int(ok[use].sum()),exact=int(hit[use].sum()),
             exact_both=int(hit[use].reshape(-1,2).all(1).sum()),tie_tokens=int((gen[use,:,5]==gen[use,:,6]).sum()),
             forced=natural[use].reshape(-1,2).sum(0).tolist(),forced_tie=int((f[use]<0).sum()),table=tab,
             gain=d.tolist(),passed=bool((d[:,0]>=.10).all() and (d[:,1]>0).all()))
    disc=report['disc']
    cal=bool(disc['well']>=.8*disc['n'] and min(disc['forced'])>=.4*disc['n'])
    return report,cal,p,f
def execute(e,rows,cfg):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(e.folder/'tokenizer.json'))
    ci=cfg['answers'];n=len(rows)
    assert all(r['program']==('ST' if i%2==0 else 'TS') for i,r in enumerate(rows))
    assert all(rows[j]['fid']==rows[j+1]['fid'] for j in range(0,n,2))
    a=[r['ids'][:] for r in rows]
    saved={};gen=[]
    for k in range(3):
        rt,h=flat(e,a,ci,k+1);saved['note'+str(k)]=h
        gen.append(rt)
        for b,i in zip(a,rt[:,4]):b.append(int(i))
    gen=np.stack(gen,axis=1)
    one=[r['step1'] for r in rows]
    forced,c1,h1,f1,i1=forward(e,one,ci,'forced')
    todo=groups(rows,cfg,gen[:,:,4].astype(int),winner(forced))
    z,c2,h2,f2,i2=forward(e,todo,ci,'final')
    z=z.reshape(n,len(cfg['arms']),3,8)
    np.savez_compressed('generation.npz',**saved,gen=gen,forced=forced,final=z,states1=h1,states2=h2,flat1=f1,flat2=f2,ix1=i1,ix2=i2)
    report,cal,p,f=summary(rows,cfg,gen,forced,z)
    with (WORK/'case_results.jsonl').open('w',encoding='utf8') as out:
        for i,r in enumerate(rows):
            ids=gen[i,:,4].astype(int).tolist()
            print(json.dumps(dict(case_id=r['case_id'],ids=ids,text=tok.decode(ids,skip_special_tokens=False),
                forced=f[i].tolist(),mid=r['mid'],gold=r['gold'],pred=p[i].tolist()),ensure_ascii=False),file=out)
    costs=dict(generate=sum(3*len(r['ids'])+3 for r in rows),forced=sum(len(x) for u in one for x in u),
         direct=sum(len(x) for u in todo[::6] for x in u),with_note=sum(len(x) for u in todo[1::6] for x in u))
    valid=c1['ok'] and c2['ok']
    return dict(metrics=report,calibrated=cal,anchors=[c1,c2],anchor_pass=valid,logical_input_tokens=costs,
        gate=cal and valid and report['confirm']['passed'] and report['lock']['passed']),['generation.npz']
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

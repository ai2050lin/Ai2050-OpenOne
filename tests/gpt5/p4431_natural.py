"""P4431. Layer-streamed BF16 natural reads and explicitly separate causal experiments."""
import ctypes, json, math, os, sys, time
from ctypes import wintypes
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from deploy.storage_policy import check_write
from deploy.test_archive_client import ROOT, save, file_sha
from shared.dist_protocol.mechanism_trace import GpuLease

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
        with t.device('meta'):
            self.net=AutoModelForCausalLM.from_config(cfg,dtype=t.bfloat16,attn_implementation='sdpa').eval()
        if cfg.model_type=='glm':
            from transformers.models.glm.modeling_glm import GlmRotaryEmbedding as Rope,apply_rotary_pos_emb
        elif cfg.model_type=='qwen3':
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as Rope,apply_rotary_pos_emb
        else:raise ValueError(cfg.model_type)
        self.cfg=cfg; self.rope=Rope(config=cfg,device='cpu').cuda()
        self.rotate=apply_rotary_pos_emb
        self.layers=self.net.model.layers
        self.width=cfg.hidden_size
        self.H=cfg.num_attention_heads
        self.G=self.H//cfg.num_key_value_heads
        self.index=json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
        self.load('model.embed_tokens')
        self.load('model.norm')
        if 'lm_head.weight' in self.index:self.load('lm_head')
        else:
            assert cfg.tie_word_embeddings
            self.net.lm_head.weight=self.net.model.embed_tokens.weight
    def load(self,name):
        from safetensors import safe_open
        mod=self.net.get_submodule(name)
        state={}
        for k in mod.state_dict():
            key=name+'.'+k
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
        shape=(*h.shape[:2],-1,128)
        q=a.q_proj(h).view(shape); k=a.k_proj(h).view(shape)
        if hasattr(a,'q_norm'):q,k=a.q_norm(q),a.k_norm(k)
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
def measure(rows,scores,design):
    colors=design['colors'];ci=design['color_ids']
    old=np.array([colors.index(r['old']) for r in rows]);new=np.array([colors.index(r['new']) for r in rows])
    y=np.array([colors.index(r['answer']) for r in rows]);ii=np.arange(len(rows))
    ok=(scores[:,:4].argmax(1)==y)&((scores[:,:4]==scores[:,:4].max(1,keepdims=True)).sum(1)==1)
    top=scores[:,5]==np.asarray(ci)[y]
    m=(scores[ii,new]-scores[ii,old]).reshape(-1,6)
    d=(m[:,2]-m[:,3]-m[:,4]+m[:,5])/2
    b=ok.reshape(-1,6)
    good=b[:,:2].all(1);joint=b[:,2:].all(1)
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for r,a,h,k,target in zip(rows,scores,ok,top,y,strict=True):
            print(json.dumps(dict(case_id=r['case_id'],family=r['family_id'],answer=r['answer'],pred=colors[int(a[:4].argmax())],
                 ok=bool(h),top1=bool(k),logp=float(a[target]-a[4]),scores=a.tolist()),ensure_ascii=False),file=f)
    sub=rows[::6]
    def desc(s):
        x=np.array(s,dtype=bool);extra=np.repeat(x,6);base=x&good
        return dict(n=int(x.sum()),base=int(base.sum()),j4=int(joint[x].sum()),all6=int((joint&good)[x].sum()),
             protected_miss=int((~b[:,[3,4]][base]).sum()),target_hits=int(b[:,[2,5]][base].sum()),
             rate=float(joint[x].mean()),j4_if_base=float((joint&base).sum()/max(1,base.sum())),
             D=float(d[x].mean()),top1=int(top[extra].sum()),ok=int(ok[extra].sum()),top4joint=int(top.reshape(-1,6)[x,2:].all(1).sum()))
    result={'all':desc([1]*len(sub))}
    for key in ['frame','split','g','order','k']:
        for v in sorted({r[key] for r in sub}):
            result[key+str(v)]=desc([r[key]==v for r in sub])
    for sp in sorted({r['split'] for r in sub}):
        for fr in sorted({r['frame'] for r in sub if r['split']==sp}):
            result[sp+str(fr)]=desc([r['frame']==fr and r['split']==sp for r in sub])
    cluster=np.array([joint[[r['e']==name for r in sub]].mean() for name in sorted({r['e'] for r in sub})])
    result['entity_sd']=float(cluster.std())
    return result

def natural(e,rows,cfg):
    pil=cfg['stage']=='pilot'
    groups=[rows[j:j+6] for j in range(0,len(rows),6)]
    assert all(len({r['family_id'] for r in g})==1 for g in groups)
    seq=[tree(g) for g in groups]
    order=sorted(range(len(seq)),key=lambda i:len(seq[i][0]))
    batches=[];step=48
    # Anchor rows from four discovery domains OR all three splits in the large grid.
    ix=[next(i for i,g in enumerate(groups) if g[0]['g']==d and g[0]['frame']==fr and g[0]['k']==0 and g[0]['order']==0)
          for d in (range(4) if pil else [0,4,7,11]) for fr in [0,1]]
    # Test the same inputs with the conventional, separate causal prefixes.
    flat=[r for i in ix for r in groups[i]]
    ref,rm,rr,rl=inputs(e,flat)
    inverse=np.argsort(order)
    marks=np.array([inverse[i] for i in ix])
    for j in range(0,len(order),step):
        batch=makebatch(e,[seq[i] for i in order[j:j+step]])
        batches.append(batch)
    def anchor():
        return t.stack([batches[j//step][0][j%step,batches[j//step][3][j%step]] for j in marks])
    fields=[bits(anchor())];diff=[]
    for i in range(len(e.layers)):
        with e.block(i) as layer:
            ref=apply(layer,ref,rm,rr)
            for bi,B in enumerate(batches):
                B[0]=apply(layer,B[0],B[1],B[2])
            a=anchor()
            diff.append(float((a[:,:,-1].flatten(0,1).float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm()))
            fields.append(bits(a))
            if i%3==0 or i+1==len(e.layers):log('trie',i+1,len(e.layers))
    h=t.cat([gather(b[0],b[3][:,:,-1]) for b in batches])[inverse].flatten(0,1).contiguous()
    del batches
    score=getscore(e,h,cfg['color_ids'])
    z=getscore(e,ref[:,-1],cfg['color_ids'])
    zz=score.reshape(-1,6,6)[ix].reshape(-1,6)
    agreement=float((zz[:,:4].argmax(1)==z[:,:4].argmax(1)).mean())
    err=float(abs(zz[:,:4]-z[:,:4]).max())
    np.savez_compressed('anchors.npz',fields=np.stack(fields),idx=ix,flat=z,trie=zz,layer_rel=diff)
    np.savez_compressed('query.npz',last=bits(h))
    report=measure(rows,score,cfg)
    return dict(metrics=report,model=e.folder.name,stage=cfg['stage'],anchor_agreement=agreement,
        anchor_max_error=err,anchor_rel=diff[-1],anchor_pass=bool(diff[-1]<.03 and agreement>=.97 and err<=.75),
        unique_tokens=sum(len(r[0]) for r in seq),elapsed=time.monotonic()-START,peak_mib=t.cuda.max_memory_allocated()/2**20),['anchors.npz','query.npz']

execute=natural

def run():
    q=json.loads(Path(os.environ['AI2050_TEST_QUESTIONS']).read_text(encoding='utf8'))
    assert WORK.resolve()==Path.cwd().resolve()
    log('start',0,1)
    e=Stream(q['snapshot']);cfg=q['design']
    t.manual_seed(4431)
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

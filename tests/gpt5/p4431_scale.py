"""P4431. Layer-streamed BF16 natural reads and explicitly separate causal experiments."""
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


def compare(rows,z,cfg):
    c=cfg['colors']
    width=np.array([r['task'] for r in rows])
    attr=np.array([r['query']%r['task'] for r in rows])
    op=np.array([r['edit'] for r in rows])
    query=np.array([r['query'] for r in rows])
    sp=np.asarray([r['split'] for r in rows])
    answer=np.array([c.index(r['answer']) for r in rows])
    assert (answer//2==attr).all()
    margin=z[np.arange(len(rows)),2*attr+1]-z[np.arange(len(rows)),2*attr]
    ok=(margin*(2*(answer%2)-1)>0)
    hit=(z[:,-1]==np.array(cfg['color_ids'])[answer])
    assert len(rows)==9792
    out={};table={}
    def rate(mask):
        return [int(ok[mask].sum()),int(mask.sum()),int(hit[mask].sum())]
    for w in (1,2,3):
        for s in ('disc','confirm','lock'):
            use=(width==w)&(sp==s)
            y=ok[use].reshape(-1,2*w+1,2*w)
            def count(a):return [int(a.sum()),len(a)]
            js=[];cal=[]
            for a in range(w):
                ids=[a,w+a]
                joint=y[:,np.array(ids)+1][:,:,ids].all((1,2))
                js.append(count(joint))
                cal.append(count(joint[y[:,0,ids].all(1)]))
            edit=use&(op>=0)
            block=edit&(op%w==attr)&(query!=op)
            other=edit&(op%w!=attr)
            out[s+str(w)]=dict(j4=js,conditional=cal,all=count(y.all((1,2))),base=rate(use&(op<0)),
              target=rate(edit&(query==op)),same_attribute_other_part=rate(block),
              other_attribute_same_part=rate(other&(query//w==op//w)),other_attribute_other_part=rate(other&(query//w!=op//w)),
              avg_tokens=float(np.mean([len(r['ids']) for r,u in zip(rows,use) if u])))
    # Predict signed second-vs-first margin, blind to model outputs at test. Strong baseline receives parsed equality bits.
    features=[]
    for r in rows:
        w=r['task'];a,b=divmod(r['query'],w);d,j=divmod(r['edit'],w)
        v=2*r['values'][b]-1
        u=1-2*r['values'][j] if d>=0 else 0
        features.append([1,v,u,int(a==r['order']),int(d==r['order']),int(d>=0),w,b,j if d>=0 else -1,
            *[int(b==k) for k in range(3)],int(a==d),int(b==j and d>=0),int(a==d and b==j),v*int(a==d and b==j)])
    x=np.asarray(features,float)
    within=np.array([r['i'] for r in rows])
    res={}
    for n in (3,6,12):
        for budget in (1,3):
            tr=(sp=='disc')&(within<n)&(width<=budget)
            for name,X in [('basic',x[:,:12]),('match',x)]:
                a=X[tr];beta=np.linalg.solve(a.T@a+.01*np.eye(a.shape[1]),a.T@margin[tr])
                pred=X@beta
                k=f'{n*4}-{budget}-{name}'
                table[k]=dict(parameters=len(beta),rows=int(tr.sum()),errors={})
                res[k]=beta
                for s in ('confirm','lock'):
                    for w in (1,2,3):
                        ix=(sp==s)&(width==w)
                        table[k]['errors'][s+str(w)]=[float(np.sqrt(np.mean((pred[ix]-margin[ix])**2))),float((pred[ix]*margin[ix]>0).mean())]
    np.savez('forecast.npz',x=x,**res)
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for r,a,b,m in zip(rows,ok,hit,margin):
            print(json.dumps(dict(case_id=r['case_id'],ok=bool(a),top1=bool(b),margin=float(m))),file=f)
    return dict(metrics=out,prediction=table,rate_fields=['binary_hits','n','vocab_top1'],prediction_fields=['rmse','winner_agreement'])
def execute(e,rows,cfg):
    groups=[list(v) for k,v in __import__('itertools').groupby(rows,key=lambda r:r['family_id'])]
    # Keep a task homogeneous within each batch.
    assert sum(map(len,groups))==9792
    batches=[]; samples=[];ids=[]
    for task in (1,2,3):
        ix=[i for i,g in enumerate(groups) if g[0]['task']==task]
        samples.extend([groups[ix[i]][j] for i in (0,48,84,143) for j in [0,len(groups[ix[i]])//2,-1]])
        seq=[tree(groups[i]) for i in ix]
        for j in range(0,len(ix),24):
            b=makebatch(e,seq[j:j+24]);batches.append(b)
        ids.extend([r['case_id'] for i in ix for r in groups[i]])
    ref,rm,rr,rl=inputs(e,samples)
    for i in range(len(e.layers)):
        with e.block(i) as layer:
            ref=apply(layer,ref,rm,rr)
            for B in batches:B[0]=apply(layer,B[0],B[1],B[2])
            if i%3==0 or i==len(e.layers)-1:log('scale',i+1,len(e.layers))
    index={key:i for i,key in enumerate(ids)}
    assert len(index)==len(rows)
    T=t.cat([gather(B[0],B[3][:,:,-1]).flatten(0,1) for B in batches])
    del batches
    h=T[[index[r['case_id']] for r in rows]]
    refval=T[[index[r['case_id']] for r in samples]]
    rel=float((refval.float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
    z=getscore(e,h,cfg['color_ids'])
    zz=getscore(e,refval,cfg['color_ids'])[:,:6]
    z0=getscore(e,ref[:,-1],cfg['color_ids'])[:,:6]
    err=float(abs(zz-z0).max());agree=float((zz.argmax(1)==z0.argmax(1)).mean())
    np.savez_compressed('query.npz',last=bits(h),scores=z,anchor_trie=zz,anchor_flat=z0)
    report=compare(rows,z,cfg)
    report.update(model=e.folder.name,anchor_agreement=agree,anchor_max=err,anchor_rel=rel,anchor_pass=rel<.03 and agree>=.94 and err<=.75)
    return report,['query.npz','forecast.npz']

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

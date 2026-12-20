"""P4440: real Qwen3 joint fruit-surface and flesh colour study. Full-sequence masks."""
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
    n=len(cases); W=64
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

def classify(arr,cfg):
    d={v:i for i,group in enumerate(cfg['choices']) for v in group}
    return [d.get(int(x[11]),-1) if x[13]>x[14] else -1 for x in arr]

from collections import defaultdict,Counter
def masked(e,part,cfg):
    # [arm, case, head, query, source], False removes an edge.
    arms=cfg['arms']; idx={k:i for i,k in enumerate(arms)}
    n=len(part);h,m,rot,loc=inputs(e,part)
    W=h.shape[1];a=len(arms)
    masks=m.unsqueeze(0).expand(a,n,1,W,W).clone()
    for j,row in enumerate(part):
        pad=W-len(row['ids'])
        for k in 'NP':
            span=[pad+v for v in row['spans'][k]]
            ctrl=list(range(pad+1,pad+1+len(span)))
            assert max(ctrl)<min(pad+min(s) for s in row['spans'].values())
            masks[idx['neutral'+k],j,0,-1,ctrl]=False
            for arm in (['noN','keepN','shift17','shift27'] if k=='N' else ['noP','keepP','controlP17','controlP27'])+['noNP']:
                masks[idx[arm],j,0,-1,span]=False
            masks[idx['relay'+k],j,0,max(span)+1:-1,span]=False
            masks[idx['isolate'+k],j,0,max(span)+1:,span]=False
    assert t.equal(masks[0],m) and t.equal(masks[-1],m)
    return h.repeat(a,1,1),masks,tuple(x.repeat(a,1,1) for x in rot)

def run_masks(e,rows,cfg):
    names=cfg['arms']
    groups=[masked(e,rows[i:i+4],cfg) for i in range(0,len(rows),4)]
    for b in range(40):
        heads=[k for l,k in cfg['heads'] if l==b]
        with e.block(b) as layer:
            for i,(h,base,angles) in enumerate(groups):
                mask=base
                if heads:
                    mask=base.expand(-1,-1,40,-1,-1).clone()
                    for arm,d in [('keepN',0),('shift17',17),('shift27',27),('keepP',0),('controlP17',17),('controlP27',27)]:
                        for k in heads:mask[names.index(arm),:,(k+d)%40,-1]=base[0,:,0,-1]
                y=apply(layer,h,mask.flatten(0,1),angles)
                n=base.shape[1]
                assert t.equal(y[:n],y[-n:]),('repeat',b)
                assert t.isfinite(y).all()
                groups[i]=(y,base,angles)
        if b%2==0 or b==39:log('masks',b+1,40)
    end=t.cat([h[:,-1].reshape(len(names),-1,e.width) for h,m,r in groups],1)
    s=np.stack([vals(e,z,cfg['choices']) for z in end])
    assert np.isfinite(s).all() and np.array_equal(s[0],s[-1])
    return s
def evaluate(e,rows,cfg):
    assert cfg['stage']=='path' and len(rows)%4==0
    s=run_masks(e,rows,cfg);arms=cfg['arms'];order={k:i for i,k in enumerate(arms)}
    np.savez_compressed('scores.npz',scores=s)
    hat=np.array([classify(arm,cfg) for arm in s])
    y=np.array([r['gold'] for r in rows])
    good=(hat==y)
    same=good[0] & (s[0,:,11]==[r['prior_top'] for r in rows])
    invariance={}
    for k in 'NP':
        cells=defaultdict(list)
        for j,row in enumerate(rows):
            key=tuple(v if u not in row['spans'][k] else -1 for u,v in enumerate(row['ids']))
            cells[key].append(j)
        arm=order['isolate'+k]
        tests=[g for g in cells.values() if len(g)>1]
        failures=[g for g in tests if len(set(s[arm,g,11]))>1]
        mx=max((float(np.ptp(s[arm,g,:11],axis=0).max()) for g in tests),default=None)
        invariance[k]=dict(groups=len(tests),failures=failures,max_group_spread=mx)
    table={};retained=[];cases=[];incl=set()
    for start in range(0,len(rows),4):
        sel=rows[start:start+4];r=sel[0]
        assert len({(z['item'],z['form']) for z in sel})==1
        assert [(z['order'],z['role']) for z in sel]==[('NP',0),('NP',1),('PN',0),('PN',1)]
        if same[start:start+4].all():
            incl.update(range(start,start+4))
            retained.append([r['noun'],r['form']])
    for stage in ('pilot','distinct','both'):
        for w in ('all',0,1):
            for o in ('NP','PN'):
                j=[i for i,row in enumerate(rows) if i in incl and row['order']==o and (stage=='both' or row['stage']==stage)
                   and (w=='all' or row['form']==w)]
                if not j:continue
                pair=good[:,j].reshape(len(arms),-1,2).all(2)
                res={k:int(v.sum()) for k,v in zip(arms,pair)}
                for role,first,second in [('N','shift17','shift27'),('P','controlP17','controlP27')]:
                    loss=~pair[order['no'+role]]
                    res['rescued'+role]=[int((loss & pair[order[arm]]).sum()) for arm in ('keep'+role,first,second)]
                table[f'{stage}_{w}_{o}']=res
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for i,r in enumerate(rows):
            print(json.dumps(dict(case_id=r['case_id'],noun=r['noun'],phrase=r['phrase'],gold=r['gold'],kept=i in incl,
                exact=bool(same[i]),top=s[:,i,11].astype(int).tolist(),hue=hat[:,i].tolist())),file=f)
    save('detail.json',dict(table=table,retained=retained,arms=arms))
    return dict(order=arms,n=len(rows),same=int(same.sum()),invariance=invariance,
       technical=bool(all(not v['failures'] and v['groups'] for v in invariance.values())),
       retained=retained,by_order={k:v for k,v in table.items() if '_all_' in k},
       limits='Discovery. Retained items selected on the correct outcome. One item can recur twice. No parameter update.'),['scores.npz','detail.json']
def run():
    q=json.loads(Path(os.environ['AI2050_TEST_QUESTIONS']).read_text(encoding='utf8'))
    assert WORK.resolve()==Path.cwd().resolve()
    log('start',0,1);t.manual_seed(4440)
    e=Stream(q['snapshot']);cfg=q['design']
    assert e.cfg.model_type=='qwen3' and e.H==40 and len(e.layers)==40
    report,files=evaluate(e,q['cases'],cfg)
    report['provenance']=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4440,tool='p4440_order')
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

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

def baseline(e,rows,cfg,label):
    groups=[inputs(e,rows[i:i+8]) for i in range(0,len(rows),8)]
    def capture():
        return bits(t.cat([h[t.arange(len(h),device='cuda')[:,None],pos] for h,mask,rot,pos in groups]))
    natural=[capture()]
    index=[];records={}
    for b in range(40):
        active=[k for j,k in cfg['heads'] if j==b]
        parts=[]
        with e.block(b) as layer:
            def hook(mod,args):
                if active:parts.append(bits(args[0][:,-1].reshape(-1,40,128)[:,active].flatten(1)))
                else:parts.append(bits(args[0][:,-1,cfg['units']]))
            if active or b==34:
                handle=(layer.self_attn.o_proj if active else layer.mlp.down_proj).register_forward_pre_hook(hook)
            for i,(h,mask,rot,pos) in enumerate(groups):
                groups[i]=(apply(layer,h,mask,rot),mask,rot,pos)
            if active or b==34:
                handle.remove()
                records['b'+str(b)]=np.concatenate(parts)
        natural.append(capture())
        if len(natural)==8 or b==39:
            name=label+'_states_%02d.npz'%(b+2-len(natural))
            np.savez_compressed(name,states=np.stack(natural))
            index.append(name);natural=[]
        if b%4==0 or b==39:log(label,b+1,40)
    obs=vals(e,t.cat([g[0][:,-1] for g in groups]),cfg['choices'])
    assert np.isfinite(obs).all()
    name=label+'_native.npz'
    np.savez_compressed(name,**records)
    return obs,index+[name]

def classify(arr,cfg):
    d={v:i for i,group in enumerate(cfg['choices']) for v in group}
    return [d.get(int(x[11]),-1) if x[13]>x[14] else -1 for x in arr]

from collections import defaultdict
def evidence(cases,scores,cfg):
    hue=classify(scores,cfg)
    group=truth(scores[:,:11])
    index={}
    for i,r in enumerate(cases):
        if r['role']==2:continue
        key=(r['item'],r['order'],r['form'],r.get('role_form',r['form']),r['role'])
        assert key not in index
        index[key]=(hue[i],int(group[i]),bool(scores[i,13]==scores[i,14]))
    assert len(index)==336
    result={};objects=[]
    for i,item in enumerate(cfg['foods']):
        stage=item['stage']
        y=[cfg['colors'].index(item[k]) for k in ['skin','flesh']]
        for o in ('NP','PN'):
            for u in range(2):
                for v in range(2):
                    data=[index[i,o,u,v,j] for j in range(2)]
                    top,g,tie=map(list,zip(*data))
                    controls=[index[-1,o,u,v,j][0] for j in range(2)]
                    counts=dict(n=1,pair=int(top==y),hue=int(-1 not in top),group=int(g==y),
                                non_hue=int(top.count(-1)),ties=int(sum(tie)),anonymous=int(controls==y))
                    key=f'{stage}_{o}_frame{u}_phrase{v}'
                    tab=result.setdefault(key,{k:0 for k in counts})
                    for k,n in counts.items():tab[k]+=n
                    objects.append(dict(item=i,order=o,frame=u,phrase=v,gold=y,observed=top,groups=g,
                                        anonymous=controls,flags=counts))
    return result,objects

def evaluate(e,rows,cfg):
    prior=ROOT/'tests/gpt5/result/routine-work/run-ha0p98yt'
    assert cfg['stage']=='crossed' and len(rows)==168
    par=cfg['docs']['parent']
    for k in ('scores.npz','questions.json','test.py'):
        assert file_sha(prior/k)==par['sha256'][k]
    old=json.loads((prior/'questions.json').read_text(encoding='utf8'))
    with np.load(prior/'scores.npz') as z:a=z['scores']
    assert len(a)==248
    s,files=baseline(e,rows,cfg,'crossed')
    np.savez_compressed('scores.npz',scores=s)
    save('local-fields.json',dict(files=[dict(name=k,bytes=Path(k).stat().st_size,sha256=file_sha(Path(k))) for k in files]))
    table,objects=evidence(old['cases']+rows,np.concatenate([a,s]),cfg)
    save('matrix.json',dict(counts=table,objects=objects))
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for r,y,x in zip(rows,classify(s,cfg),s):
            print(json.dumps(dict(case_id=r['case_id'],gold=r['gold'],top=int(x[11]),hue=y,
                correct=y==r['gold'] if r['gold']>=0 else None)),file=f)
    return dict(groups=table,limits='Discovery, exposed identities. Frame bundles instruction and answer cue. No causality or complete-answer claim.'),['scores.npz','local-fields.json','matrix.json']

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

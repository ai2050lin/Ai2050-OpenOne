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
def selected(e,b,B,loc):
    x,m,ang,_=B
    q,k,_=e.qkv(b,x,ang)
    stop=loc[:,:,-1]
    n=len(x);ix=t.arange(n,device=x.device)[:,None]
    sub=q.transpose(1,2)[ix,stop].transpose(1,2)
    scores=t.matmul(sub.float(),k.float().transpose(-2,-1))*b.self_attn.scaling
    scores.masked_fill_(~m[:,0][ix,stop][:,None],-t.inf)
    return scores.log_softmax(-1).transpose(1,2).gather(3,loc[:,:,:6][:,:,None,:].expand(-1,-1,e.H,-1))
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
def middle_report(rows,z,logp,cfg):
    C=cfg['colors'];names=['right','wrong','stale','blank','own']
    n=len(rows)//30
    ref=rows[::30]
    idx=np.arange(len(rows))
    pred=forced(z);gold=truth(rows,cfg)
    ok=(pred==gold).reshape(n,2,5,3)
    alt=np.array([C.find(r['implied']) for r in rows])
    follow=((pred==alt)&(alt>=0)).reshape(n,2,5,3)
    prior=np.array([[r['init']==r['prior'][0],r['init'][1]+r['init'][0]+r['init'][2]==r['prior'][1],
        r['init'][0]+r['init'][2]+r['init'][1]==r['prior'][2]] for r in ref]).all(1)
    bare=np.array([r['prior'][3][r['role']]==r['answer'] for r in rows]).reshape(n,2,5,3)[:,:,0,:].all((1,2))
    mid=np.array([([0,2,1] if r['program']=='ST' else [1,0,2])[r['role']] for r in rows])
    original=np.array([r['init'].index(r['answer']) for r in rows])
    last=np.array([C.index(r['init'][k]) for r,k in zip(rows,mid)])
    current=np.array([C.find(r['mark'][r['role']]) for r in rows])
    best=logp.argmax(-1);main=best[:,0]
    recall=(main==mid+3).reshape(n,2,5,3)
    P=np.exp(logp[:,0,:])
    con=np.array([r['split'] for r in ref]);g=np.array([r['g'] for r in ref]);j=np.array([r['j'] for r in ref])
    def fmt(x):return np.asarray(x).reshape(n,2,5,3)
    ones=fmt(z[:,-1]==np.asarray(cfg['color_ids'])[gold])
    mass=fmt(P[:,3:].sum(1));initial=fmt(P[:,:3].sum(1))
    # Competing predictions have the same question and original state. No final answer enters prediction.
    summaries={};forecasts={}
    M={k:np.array(v) for k,v in cfg['frozen']['matrix'].items()}
    learned=np.array([C.find(r['mark'][M[r['program'][-1]][r['role']].argmax()]) for r in rows])
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for i,r in enumerate(rows):
            print(json.dumps(dict(case_id=r['case_id'],pred=int(pred[i]),answer=int(gold[i]),implied=int(alt[i]),
                 learned=int(learned[i]),head=int(main[i]),expected_note_source=int(mid[i]+3),scores=z[i].tolist())),file=f)
    for s in ['disc','confirm','lock']:
        take=con==s;valid=prior&take
        joint=ok.all((1,3))
        boot=hierarchical(g[take],j[take])
        good=joint[take]
        difference=boot(good[:,0])-np.stack([boot(good[:,a]) for a in [1,2,3]]).max(0)
        tab={};ci=np.quantile(difference,[.025,.975]).tolist()
        for k,name in enumerate(names):
            def avg(x):return float(x[take,:,k].mean())
            def match(values):return avg(fmt((pred==values)&(pred!=-1)))
            tab[name]=dict(joint=int(joint[take,k].sum()),eligible_joint=int(joint[valid,k].sum()),correct=avg(ok),top=avg(ones),
                        follows_note=avg(follow),head_mid=avg(recall),mid_mass=avg(mass),initial_mass=avg(initial),
                        head_original=avg(fmt(main==original)),copy_note=match(current),last_on_initial=match(last),
                        learned_agreement=match(learned),gain=int((joint[:,k]&~bare&take).sum()),loss=int((~joint[:,k]&bare&take).sum()))
        delta=float(good[:,0].mean()-good[:,1:4].mean(0).max())
        summaries[s]=dict(n=int(take.sum()),eligible=int(valid.sum()),bare=int(bare[take].sum()),
             gain_vs_controls=delta,interval=ci,gate=bool(not cfg['frozen']['diagnostic_only'] and ci[0]>0 and delta>=.1),
             table=tab)
    # If all primitive answers are correct, own and right conditions are the same tree nodes.
    assert np.array_equal(ok[prior,:,0],ok[prior,:,4])
    return dict(metrics=summaries,heads=[cfg['frozen']['step_head'],cfg['frozen']['copy_head']],ties=int((pred<0).sum()))
def execute(e,rows,cfg):
    width=36;n=len(rows)//width
    rows0=rows
    mix=np.asarray([ix for i in range(n) for ix in list(range(i*30,i*30+30))+list(range(n*30+i*6,n*30+i*6+6))])
    rows=[rows[i] for i in mix]
    # extra three colour positions go immediately after the three original ones
    for r in rows:r['pos']=r['pos'][:3]+r['midpos']+r['pos'][3:]
    groups=[rows[i:i+width] for i in range(0,len(rows),width)]
    assert all(len({r['family_id'] for r in g})==1 for g in groups)
    # Native model anchor, identical causal prefix run without neighbouring branches.
    a0=list(np.linspace(0,n-1,8,dtype=int))
    ids=[int(j*width+k) for j in a0 for k in [1,4,8,11,18,32]]
    step=10
    b=[makebatch(e,[tree(g) for g in groups[j:j+step]]) for j in range(0,n,step)]
    ref,rm,rr,rl=inputs(e,[rows[i] for i in ids])
    def anchor():
        return bits(t.stack([b[j//(width*step)][0][j//width%step,b[j//(width*step)][3][j//width%step,j%width]] for j in ids]))
    a=[anchor()];att={}
    heads=[cfg['frozen']['step_head'],cfg['frozen']['copy_head']]
    for layer in range(len(e.layers)):
        with e.block(layer) as block:
            ref=apply(block,ref,rm,rr)
            pieces=[]
            for B in b:
                if layer in [x[0] for x in heads]:
                    pieces.append(selected(e,block,B,B[3]).flatten(0,1))
                B[0]=apply(block,B[0],B[1],B[2])
            for l,h in heads:
                if layer==l:att[l,h]=t.cat(pieces)[:,h].cpu().numpy()
            a.append(anchor())
            if layer%3==0 or layer+1==len(e.layers):log('layers',layer+1,len(e.layers))
    vals=t.cat([gather(B[0],B[3][:,:,-1]).flatten(0,1) for B in b])
    del b
    inv=mix.argsort()
    att=np.stack([att[tuple(k)][inv] for k in heads],axis=1)
    assert np.isfinite(att).all()
    rel=float((vals[ids].float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
    z=getscore(e,vals,cfg['color_ids'])
    f=getscore(e,ref[:,-1],cfg['color_ids'])
    err=float(np.abs(z[ids,:4]-f[:,:4]).max());agree=float((z[ids,:4].argmax(1)==f[:,:4].argmax(1)).mean())
    z=z[inv]
    np.savez_compressed('query.npz',last=bits(vals)[inv],anchors=np.stack(a),idx=mix[ids],flat=f,scores=z)
    np.savez_compressed('attention.npz',logp=att)
    summary=middle_report(rows0[:n*30],z[:n*30],att[:n*30],cfg)
    neutral=rows0[n*30:]; y=truth(neutral,cfg);p=forced(z[n*30:])
    test=(p==y).reshape(n,2,3).all(-1)
    with open('case_results.jsonl','a',encoding='utf8') as writer:
        for i,r in enumerate(neutral):
            print(json.dumps(dict(case_id=r['case_id'],answer=int(y[i]),pred=int(p[i]),scores=z[n*30+i].tolist())),file=writer)
    parts=np.array([r['split'] for r in neutral[::6]])
    before=np.array([r['init']==r['prior'][0] for r in rows0[:n*30:30]])
    summary['initial']={s:[int((parts==s).sum()),int(before[parts==s].sum()),*test[parts==s].sum(0).tolist()] for s in ['disc','confirm','lock']}
    summary.update(model=e.folder.name,anchor_agreement=agree,anchor_max=err,anchor_rel=rel,
       anchor_pass=bool(rel<.03 and err<=.75 and agree>=.95))
    return summary,['query.npz','attention.npz']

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

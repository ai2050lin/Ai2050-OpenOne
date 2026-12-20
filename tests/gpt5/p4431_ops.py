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

from collections import defaultdict
def compare(rows,z,last,cfg):
    C=cfg['colors']; programs=cfg['selection']['programs'];tri=cfg['selection']['tri']
    def strict(row):
        v=row[:4]
        return int(v.argmax()) if (v==v.max()).sum()==1 else -1
    pred=np.asarray([strict(a) for a in z])
    gold=np.array([C.index(r['answer']) for r in rows])
    ok=pred==gold
    grp=defaultdict(list)
    for j,r in enumerate(rows):grp[r['family_id']].append(j)
    joint=defaultdict(list)
    for k,ids in grp.items():
        task=rows[ids[0]]['task'];sp=rows[ids[0]]['split']
        checks=defaultdict(list)
        for j in ids:checks[rows[j]['program']].append(bool(ok[j]))
        c={code:all(flags) for code,flags in checks.items()}
        def add(measure,value):
            for split in ('all',sp):joint[split+'_'+task+'_'+measure].append(value)
        for label,v in c.items():add(label or 'I',v)
        if task=='part':
            add('equal',c['AS'] and c['SB'])
            add('opposite',c['AS'] and c['SA'])
            add('three',c['AS'] and c['SB'] and c['SA'])
            add('reverse',c['AB'] and c['BA'])
            add('idempotent',c['A'] and c['AA'])
        elif task=='triple':
            add('order',c['ST'] and c['TS'])
            add('braid',c['STS'] and c['TST'])
            add('restore',c['SS'] and c['TT'] and c[''])
        else:add('paired',c['stay'] and c['exchange'])
    counts={k:[int(sum(v)),len(v)] for k,v in joint.items()}
    # Learn a shared soft slot transition from model output on zero/one-step discovery only.
    # Initial colour slots plus edit colour. No answer label, new-task activation or multi-step outcome is used to fit it.
    # Same-colour binary S is unidentifiable, so transfer first pair permutation from three distinct slots.
    take=np.array([r['task'] in ('part','triple') for r in rows])
    split=np.array([r['split'] for r in rows])
    depth=np.array([len(r['program']) for r in rows])
    train=(split=='disc')&(depth<=1)&take
    task=np.array([r['task'] for r in rows])
    role=np.array([r['role'] for r in rows])
    prog=np.array([r['program'] for r in rows])
    eye=np.eye(4,dtype=np.float32)
    Z=np.asarray(z[:,:4],np.float32).copy();Z-=Z.mean(1,keepdims=True)
    M={}
    for op in ['A','B','S','T']:
        part=op in 'AB'; d=2 if part else 3
        A=np.zeros((d,d+int(part)),np.float32)
        for j in np.flatnonzero(train&(prog==op)&(task==('part' if part else 'triple'))):
            r=rows[j]; a=r['init']+(r['new'] if part else '')
            if pred[j]<0 or C[pred[j]] not in a:continue
            if part and C[pred[j]]==a[0]:
                # Identity between equal initial colours is unidentifiable. Use the queried slot on a keep.
                A[role[j],role[j]]+=1
            else:A[role[j],a.index(C[pred[j]])]+=1
        A/=np.maximum(1,A.sum(1,keepdims=True));M[op]=A
    def predict(r,program,kind):
        x=eye[[C.index(c) for c in r['init']]].copy()
        for op in program:
            if op in 'AB':
                if kind=='exact':x['AB'.index(op)]=eye[C.index(r['new'])]
                else:x=M[op]@np.vstack((x,eye[C.index(r['new'])]))
            else:
                i='ST'.index(op)
                if kind=='exact':x[[i,i+1]]=x[[i+1,i]]
                else:x=M[op][:len(x),:len(x)]@x
        return x[r['role']]
    idx=np.flatnonzero(take)
    base=[];ops=defaultdict(list)
    for i in idx:
        r=rows[i];p=r['program'];c=r['init'];k=r['role']
        b=np.r_[1.,len(c)==2,r['order'],eye[k],eye[C.index(c[k])],eye[C.index(c[0])],eye[C.index(c[-1])],
                eye[C.index(r['new'])] if 'A' in p or 'B' in p else np.zeros(4),[p.count(op) for op in 'ABST']]
        base.append(b)
        for kind,program in [('last',p[-1:]),('compose',p),('exact',p)]:
            ops[kind].append(predict(r,program,kind))
    base=np.asarray(base,dtype=np.float32)
    # All prediction tables are complete before evaluating the held out rows.
    check=np.asarray(ops['exact']).argmax(1)
    assert (check==gold[idx]).all()
    train2=train[idx]
    assert not (depth[idx][train2]>1).any()
    h=last[idx]
    scores=Z[idx]
    metrics={};arrays={};hits={}
    def fit(label,features,training):
        x=features[training].astype(float)
        P=np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T).astype('f4')
        B=P@h[training];G=P@scores[training]
        result=features@G;hits[label]=result.argmax(1)
        arrays[label+'_logits']=result;arrays[label+'_coeff']=B;arrays[label+'_out']=G
        # training may be a boolean mask or an integer index vector. Count selected rows.
        metrics[label]=dict(n=int(x.shape[0]),features=features.shape[1],errors={})
        for sp in ['confirm','lock']:
            for group,mask in [('over1',depth[idx]>=2),('binary',(depth[idx]>=2)&(task[idx]=='part')),
                               ('three',(depth[idx]==3)&(task[idx]=='triple')),('perm',(depth[idx]==2)&(task[idx]=='triple'))]:
                test=(split[idx]==sp)&mask
                def err(x,y,ref):return float(np.sum((x-y)**2,dtype=float)/max(np.sum((x-ref)**2,dtype=float),1e-12))
                gerr=err(scores[test],result[test],scores[train2].mean(0))
                herr=err(h[test],features[test]@B,h[train2].mean(0))
                metrics[label]['errors'][sp+group]=[int(test.sum()),float((hits[label][test]==pred[idx][test]).mean()),gerr,herr]
    fit('bag',base,train2)
    for kind in ops:fit(kind,np.column_stack((base,ops[kind])).astype('f4'),train2)
    # Equal-row-budget multi-step comparison trained on discovery only.
    order=np.random.default_rng(4431).permutation(np.flatnonzero(split[idx]=='disc'))[:int(train2.sum())]
    direct=np.array([[float(r['program']==p) for p in sorted(set(programs+tri))] for r in (rows[i] for i in idx)],np.float32)
    fit('direct',np.column_stack((base,direct)),order)
    arrays['mapping']=idx
    np.savez_compressed('forecast.npz',**arrays)
    with open('case_results.jsonl','w',encoding='utf8') as f:
        m=0
        for j,r in enumerate(rows):
            row=dict(case_id=r['case_id'],split=r['split'],answer=r['answer'],pred=int(pred[j]),scores=z[j].tolist(),ok=bool(ok[j]))
            if take[j]:
                row['predict']={name:int(p[m]) for name,p in hits.items()};m+=1
            print(json.dumps(row,ensure_ascii=False),file=f)
    return dict(counts=counts,transition={k:a.tolist() for k,a in M.items()},prediction=metrics,
        metric_order=['n','winner_agreement','relative_centered_logit_sse','relative_residual_sse'],ties=int((pred<0).sum()))

def execute(e,rows,cfg):
    groups=[list(v) for k,v in __import__('itertools').groupby(rows,key=lambda r:r['family_id'])]
    # Keep a task homogeneous within each batch.
    assert sum(map(len,groups))==18144
    batches=[]; samples=[];ids=[]
    for task in ('part','triple','tag','name','neg'):
        ix=[i for i,g in enumerate(groups) if g[0]['task']==task]
        samples.extend([groups[ix[i]][j] for i in (0,148,262) for j in [0,-1]])
        seq=[tree(groups[i]) for i in ix]
        for j in range(0,len(ix),24):
            b=makebatch(e,seq[j:j+24]);batches.append(b)
        ids.extend([r['case_id'] for i in ix for r in groups[i]])
    ref,rm,rr,rl=inputs(e,samples)
    for i in range(len(e.layers)):
        with e.block(i) as layer:
            ref=apply(layer,ref,rm,rr)
            for B in batches:B[0]=apply(layer,B[0],B[1],B[2])
            if i%3==0 or i==len(e.layers)-1:log('operations',i+1,len(e.layers))
    index={key:i for i,key in enumerate(ids)}
    assert len(index)==len(rows)
    T=t.cat([gather(B[0],B[3][:,:,-1]).flatten(0,1) for B in batches])
    del batches
    h=T[[index[r['case_id']] for r in rows]]
    refval=T[[index[r['case_id']] for r in samples]]
    rel=float((refval.float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
    z=getscore(e,h,cfg['color_ids'])
    zz=getscore(e,refval,cfg['color_ids'])[:,:4]
    z0=getscore(e,ref[:,-1],cfg['color_ids'])[:,:4]
    err=float(abs(zz-z0).max());agree=float((zz.argmax(1)==z0.argmax(1)).mean())
    np.savez_compressed('query.npz',last=bits(h),anchor_trie=zz,anchor_flat=z0)
    report=compare(rows,z,h.float().cpu().numpy(),cfg)
    report.update(model=e.folder.name,anchor_agreement=agree,anchor_max=err,anchor_rel=rel,anchor_pass=rel<.03 and agree>=.966 and err<=.75)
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

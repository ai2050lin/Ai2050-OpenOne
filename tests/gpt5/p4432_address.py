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

def take_rot(a,ix):
    return {k:take_rot(v,ix) for k,v in a.items()} if isinstance(a,dict) else tuple(z[ix] for z in a)
def transform(e,layer,x,mask,ang,fn):
    def hook(mod,inputs):
        return (fn(inputs[0]),)
    handler=layer.self_attn.o_proj.register_forward_pre_hook(hook)
    try:return apply(layer,x,mask,ang)
    finally:handler.remove()
def cue(e,block,x,m,a,l):
    # The cue and question are siblings. Causal masking forbids attending to any question.
    q,k,_=e.qkv(block,x,a)
    n=len(x);ii=t.arange(n,device=x.device)
    Q=q.transpose(1,2)[ii[:,None,None],l[:,:6,-2:]]
    K=k.transpose(1,2)[ii[:,None,None],l[:,0,:9].view(n,3,3)]
    return (t.einsum('bcthd,bsjhd->bhctsj',Q.float(),K.float())*block.self_attn.scaling).half()
def perturb(e,block,x,m,a,l,head):
    n,w=x.shape[:2];ii=t.arange(n,device=x.device)[:,None];qidx=l[:,:, -1]
    q,k,v=e.qkv(block,x,a);d=v.shape[-1]
    src=l[:,0,6:9]
    wts=(gather(q[:,head],qidx).float()@k[:,head].float().transpose(-2,-1))*block.self_attn.scaling
    prob=wts.masked_fill(~gather(m[:,0],qidx),-t.inf).softmax(-1)
    coeff=prob.gather(-1,src[:,None].expand(-1,3,-1))
    values=gather(v[:,head],src).float()
    captured=[]
    def keep(y):
        captured.append(y.view(n,w,e.H,d)[ii,qidx,head].float())
        return y
    base=transform(e,block,x,m,a,keep)
    real=captured[0]
    discrepancy=float((real-prob@v[:,head].float()).norm()/real.norm().clamp_min(1e-7))
    assert discrepancy<.035
    def intervention(y,name):
        z=y.clone().view(n,w,e.H,d)
        if name=='cut':z[ii,qidx,head]=0
        if name=='ctrl':
            j=(head+1)%e.H;oth=z[ii,qidx,j].float()
            z[ii,qidx,j]=(oth-t.nn.functional.normalize(oth,dim=-1)*real.norm(dim=-1,keepdim=True)).to(y.dtype)
        if name=='rotate':
            z[ii,qidx,head]=(real+(coeff.roll(1,dims=-1)-coeff)@values).to(y.dtype)
        return z.reshape_as(y)
    outputs={name:transform(e,block,x,m,a,lambda y:intervention(y,name)) for name in ['cut','ctrl','rotate']}
    return base,outputs,coeff.cpu().numpy(),discrepancy
def source(e,h,pos,core,cfg):
    n=len(core);C=cfg['colors'];d=h.device
    def tensor(x):return t.as_tensor(x,device=d)
    x=gather(h,pos).float()
    train=tensor([r['split']=='disc' for r in core]);old=tensor([C.index(r['old']) for r in core])
    new=tensor([C.index(r['new']) for r in core])
    samp=[x[train&(old==c)].flatten(0,1) for c in range(4)]
    assert min(map(len,samp))>0
    proto=t.stack([a.mean(0) for a in samp])
    noise=t.stack([a.var(0,unbiased=False) for a in samp]).mean(0)
    rank=(proto.var(0,unbiased=False)/(noise+1e-6)).argsort(descending=True,stable=True)
    rand=t.randperm(e.width,device=d);ii=t.arange(n*3,device=d);at=pos.reshape(-1)
    ref=h.repeat_interleave(3,0);original=ref[ii,at]
    wanted=proto[new].repeat_interleave(3,0).to(h.dtype)
    out={}
    for key,sel in [('one',rank[:1]),('main',rank[:e.width//4]),('random',rand[:e.width//4]),('full',rank)]:
        v0=original.clone();v0[:,sel]=wanted[:,sel]
        arm=ref.clone();arm[ii,at]=v0;out[key]=arm
    np.savez_compressed('prototype.npz',prototype=proto.cpu().numpy(),rank=rank.cpu().numpy(),rand=rand.cpu().numpy(),
                  states=bits(gather(h,pos)),noise=noise.cpu().numpy())
    return out
def select_address(qk,expected,disc):
    # qk layers x examples x heads x 6 cues x 2 query cuts x 3 boundaries x 3 physical occurrences
    selectors={};chosen={};scores={}
    for s,name in [(0,'name'),(3,'tag')]:
        z=qk[:,:,:,s:s+3]
        p=z.argmax(-1)
        p=np.where((z==z.max(-1,keepdims=True)).sum(-1)==1,p,-1)
        correct=p==expected[None,:,None,:,None,None]
        metric=correct[:,disc].mean((1,3))
        ix=np.unravel_index(metric.argmax(),metric.shape)
        l,h,tap,bound=map(int,ix)
        selectors[name]=dict(layer=l,head=h,tap=tap,boundary=['tag','name','colour'][bound],fit=float(metric[ix]))
        chosen[name]=p[l,:,h,:,tap,bound]
        scores[name]=metric
        # A stricter source-only selector must point directly at a colour, without using the other two boundaries.
        i=np.unravel_index(metric[:,:,:,2].argmax(),metric.shape[:-1])
        l,h,tap=map(int,i)
        selectors[name+'_colour']=dict(layer=l,head=h,tap=tap,boundary='colour',fit=float(metric[i+(2,)]))
        chosen[name+'_colour']=p[l,:,h,:,tap,2]
    return selectors,chosen,scores
def point_test(e,b,h,mask,angles,loc,core,cfg):
    # Reuse one final block, pooled across all fixed physical write locations; all fits on discovery.
    device=h.device
    W=b.mlp.down_proj.weight
    native=[];units=[]
    mb=24
    for j in range(0,len(h),mb):
        sl=slice(j,j+mb);ends=loc[sl,:,-1]
        hook=b.mlp.down_proj.register_forward_pre_hook(lambda _,args:units.append(gather(args[0],ends)))
        y=apply(b,h[sl],mask[sl],take_rot(angles,sl));hook.remove()
        native.append(gather(y,ends))
    y=t.cat(native);z=t.cat(units)
    # Match every edited physical slot to the role asked. Attribute output signs are only for discovery selection.
    idx=t.tensor([j*3+p for j,r in enumerate(core) if r['split']=='disc' for p in range(3)],device=device)
    roles=t.tensor([role for r in core if r['split']=='disc' for role in r['order']],device=device)
    colour=cfg['colors']
    U=e.net.lm_head.weight[cfg['color_ids']].float()
    nr=[colour.index(r['new']) for r in core if r['split']=='disc' for p in range(3)]
    od=[colour.index(r['old']) for r in core if r['split']=='disc' for p in range(3)]
    direction=(U[nr]-U[od])*(e.net.model.norm.weight.float()+int(e.gem))
    def delta(values):
        a=values[idx].float()
        return (a[t.arange(len(a),device=device),roles]-a.mean(1))*1.5
    i=int((delta(y)*direction).mean(0).abs().argmax())
    score=(delta(z)*direction[:,i,None]).mean(0)*W[i].float()
    j=int(score.abs().argmax())
    distance=(W[i].float().abs()-W[i,j].abs()).abs()
    distance[j]=t.inf
    k=int(distance.argmin())
    assert k!=j and W[i,j]!=0
    weights=[float(W[i,r]) for r in [j,k]]
    branches={}
    for key in ['unit','scalar','other','restore']:
        which=k if key=='other' else j
        old=W[i,which].clone()
        temp=[]
        try:
            if key in ('scalar','other'):W[i,which]=0
            for x0 in range(0,len(h),mb):
                sl=slice(x0,x0+mb);end=loc[sl,:,-1]
                def erase(_,args):
                    val=args[0].clone();val[t.arange(len(val),device=device)[:,None],end,j]=0
                    return (val,)
                if key=='unit':hook=b.mlp.down_proj.register_forward_pre_hook(erase)
                out=apply(b,h[sl],mask[sl],take_rot(angles,sl))
                if key=='unit':hook.remove()
                temp.append(gather(out,end))
        finally:W[i,which]=old
        if key=='restore':assert t.equal(y,t.cat(temp))
        else:branches[key]=t.cat(temp)
    info=dict(layer=len(e.layers)-1,coord=i,unit=j,control_unit=k,weights=weights,restored=True)
    np.savez_compressed('scalar.npz',scale=score.cpu().numpy(),value=bits(z[:,:,[j,k]]),coordinate=bits(y[:,:,i]),
                         after_ko=bits(branches['scalar'][:,:,i]),control=bits(branches['other'][:,:,i]))
    return y,branches,info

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

def addr_report(rows,score,qk,info,cfg):
    core=rows[::9];n=len(core);C=cfg['colors']
    sp=np.array([r['split'] for r in core]);g=np.array([r['g'] for r in core]);j=np.array([r['j'] for r in core])
    roles=np.array([r['order'] for r in core])
    expected=roles.argsort(1)
    selected,addresses,disc_scores=select_address(qk,expected,sp=='disc')
    idx=np.arange(n)[:,None]
    order=np.arange(3)[None]
    old=np.array([C.index(r['old']) for r in core]);new=np.array([C.index(r['new']) for r in core])
    y=np.where(np.eye(3,dtype=bool)[None,:,:],new[:,None,None],old[:,None,None])
    def win(x):
        a=x[...,:4]
        return np.where((a==a.max(-1,keepdims=True)).sum(-1)==1,a.argmax(-1),-1)
    good=(win(score['base'])==old[:,None]).all(1)
    sets={};summary={};predictions={}
    def add(key,x,which):
        s=x[idx,which.clip(0,2)]
        pred=win(s)
        pred[which<0]=-1
        predictions[key]=pred
        ok=pred==y
        m=s[idx,order,order,new[:,None]]-s[idx,order,order,old[:,None]]
        sets[key]=dict(joint=ok.all((1,2)),target=ok[:,range(3),range(3)].mean(1),
            error=(~ok[:,~np.eye(3,dtype=bool)]).mean(1),margin=m.mean(1))
    for key,x in score.items():
        if key!='base':add(key,x,expected)
    for key,x in addresses.items():add('auto_'+key,score['main'],x)
    add('cyclic',score['main'],np.where(addresses['tag']>=0,(addresses['tag']+1)%3,-1))
    add('matched_random',score['random'],addresses['tag'])
    for name in ['disc','confirm','lock']:
        use=sp==name
        keep=use&good
        n0=int(keep.sum())
        boot=hierarchical(g[use],j[use])
        table={}
        for key,v in sets.items():
            sub={k:(float(x[keep].mean()) if n0 else None) for k,x in v.items()}
            sub.update(count=int(v['joint'][use].sum()),passed=int(v['joint'][keep].sum()))
            table[key]=sub
        a=sets['auto_tag']
        delta=boot(a['joint'][use])-np.maximum(boot(sets['cyclic']['joint'][use]),boot(sets['matched_random']['joint'][use]))
        family=4*g+j
        ctr=np.unique(family[keep])
        fail=int(sum((a['error'][keep&(family==v)]>0).any() for v in ctr))
        N=len(ctr);left=0.;right=1.
        for _ in range(60):
            p=(left+right)/2
            if sum(math.comb(N,x)*p**x*(1-p)**(N-x) for x in range(fail+1))>.05:left=p
            else:right=p
        def effect(a,b):
            d=sets[a]['margin']-sets[b]['margin']
            return [float(d[use].mean()),*np.quantile(boot(d[use]),[.025,.975]).tolist()]
        gains=np.quantile(delta,[.025,.975]).tolist()
        summary[name]=dict(n=int(use.sum()),eligible=n0,triples=N,fail=fail,upper=right,advantages=gains,
            baseline=float(good[use].mean()),addresses={k:[float((x[use]==expected[use]).mean()),float((x[use]==expected[use]).all(1).mean())] for k,x in addresses.items()},
            contrasts={k:effect('main',k) for k in ('cut','ctrl','rotate','unit','scalar','other')},
            vs_ctrl=effect('ctrl','cut'),vs_other=effect('other','scalar'),table=table)
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for i,r in enumerate(rows):
            k=i//9;role=r['role'];typ=r['cue']
            if typ=='query':
                rec=dict(base=int(win(score['base'][k,role])),eligible=bool(good[k]),
                    predictions={key:x[k,:,role].tolist() for key,x in predictions.items()},
                    gold=y[k,:,role].tolist(),scores={key:x[k,:,role].tolist() for key,x in score.items() if key!='base'})
            else:rec=dict(expected_position=int(expected[k,role]),chosen=int(addresses[typ][k,role]),
                      colour_only=int(addresses[typ+'_colour'][k,role]))
            print(json.dumps(dict(case_id=r['case_id'],**rec)),file=f)
    np.savez_compressed('selection.npz',expected=expected,**addresses,**{'fit_'+k:v for k,v in disc_scores.items()})
    return dict(selectors=selected,scalar=info,metrics=summary,gate=bool(summary['disc']['baseline']>=.8 and
          all(summary[s]['upper']<=.05 and summary[s]['advantages'][0]>0 for s in ['confirm','lock'])))

def execute(e,rows,cfg):
    core=rows[::9];n=len(core)
    cues=[tree(rows[i:i+6]) for i in range(0,len(rows),9)]
    read=[tree(rows[i+6:i+9]) for i in range(0,len(rows),9)]
    X,M,A,L=makebatch(e,cues)
    h,m,ang,loc=makebatch(e,read)
    assert t.equal(loc[:,0,:10],loc[:,2,:10]) and t.equal(L[:,0,:10],L[:,5,:10])
    positions=loc[:,0,6:9]
    qidx=np.linspace(0,n-1,16,dtype=int)
    flat=[rows[j*9+k] for j in qidx for k in (6,7,8)]
    ref,rm,rr,rl=inputs(e,flat)
    hop,head=cfg['head']
    depth=len(e.layers)//4
    assert depth<hop<len(e.layers)-1
    active={'base':h};del h
    bank=[];dev=[];att=[];hidden={};anchors=[]
    ii=t.arange(3*n,device=m.device)//3
    repm=m[ii];repa=take_rot(ang,ii);repl=loc[ii]
    mb=24
    for i in range(len(e.layers)):
        if i==depth:active.update(source(e,active['base'],positions,core,cfg))
        with e.block(i) as block:
            ref=apply(block,ref,rm,rr)
            pieces=[]
            for j in range(0,n,mb):
                sl=slice(j,j+mb);a=take_rot(A,sl)
                pieces.append(cue(e,block,X[sl],M[sl],a,L[sl]))
                X[sl]=apply(block,X[sl],M[sl],a)
            bank.append(t.cat(pieces).cpu().numpy())
            pending={}
            for name in list(active):
                if i+1==len(e.layers) and name=='main':continue
                x=active[name]
                fullmask,fullang,fullloc=(m,ang,loc) if name=='base' else (repm,repa,repl)
                for j in range(0,len(x),mb):
                    sl=slice(j,j+mb);a=take_rot(fullang,sl)
                    if name=='main' and i==hop:
                        out,alts,p,err=perturb(e,block,x[sl],fullmask[sl],a,fullloc[sl],head)
                        for k,v in alts.items():
                            if k not in pending:pending[k]=t.empty_like(x)
                            pending[k][sl]=v
                        att.append(p);dev.append(err)
                        x[sl]=out
                    else:x[sl]=apply(block,x[sl],fullmask[sl],a)
                if i+1==len(e.layers):
                    hidden[name]=gather(x,fullloc[:,:,-1]);del active[name]
                del x
            active.update(pending)
            del pending
            if i+1==len(e.layers):
                out,alts,info=point_test(e,block,active.pop('main'),repm,repa,repl,core,cfg)
                hidden['main']=out;hidden.update(alts)
            else:
                anchors.append(bits(gather(active['base'][qidx],loc[qidx,:,-1])))
            if i%3==0 or i in (hop,len(e.layers)-1):log('address',i+1,len(e.layers))
    anchors.append(bits(hidden['base'][qidx]))
    qk=np.stack(bank)
    assert np.isfinite(qk).all()
    v=hidden['base'][qidx].flatten(0,1)
    rel=float((v.float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
    flat=getscore(e,ref[:,-1],cfg['color_ids']);sample=getscore(e,v,cfg['color_ids'])
    err=float(abs(flat[:,:4]-sample[:,:4]).max());agree=float((flat[:,:4].argmax(1)==sample[:,:4].argmax(1)).mean())
    score={};store={}
    for key,x in hidden.items():
        shape=(n,3) if key=='base' else (n,3,3)
        score[key]=getscore(e,x.flatten(0,1),cfg['color_ids']).reshape(*shape,6)
        store[key]=bits(x).reshape(*shape,e.width)
    np.savez_compressed('query.npz',**store,anchor=np.stack(anchors),idx=qidx,flat=flat,trie=sample)
    np.savez_compressed('routing.npz',qk=qk,readout_attention=np.concatenate(att))
    result=addr_report(rows,score,qk,info,cfg)
    result.update(model=e.folder.name,read_head=cfg['head'],depth=depth,anchor_pass=rel<.03 and err<=.75 and agree>=.95,
        anchor_rel=rel,anchor_agreement=agree,anchor_max=err,recompose=max(dev))
    return result,['query.npz','prototype.npz','selection.npz','routing.npz','scalar.npz']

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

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

def attention(e,b,h,mask,angles,loc,c):
    # At query readout only. This is separate from the upstream prefix edit.
    j=c['head']; k=(j+1)%e.H
    n,w=h.shape[:2];d=h.device
    ii=t.arange(n,device=d)[:,None];end=loc[:,:,-1];src=loc[:,0,2:4]
    q,K,v=e.qkv(b,h,angles)
    prob=(gather(q[:,j],end).float()@K[:,j].float().transpose(-1,-2))*b.self_attn.scaling
    prob=prob.masked_fill(~gather(mask[:,0],end),-t.inf).softmax(-1)
    a=prob.gather(2,src[:,None].expand(-1,2,-1))
    saved=[];hook=b.self_attn.o_proj.register_forward_pre_hook(lambda _,args:saved.append(args[0]))
    baseline=apply(b,h,mask,angles);hook.remove()
    z=saved[0].view(n,w,e.H,128)
    z0=z[ii,end,j].float();v0=v[:,j].float()
    rel=float((prob@v0-z0).norm()/z0.norm())
    assert rel<.025
    res={}
    for key in ['head','ctrl','swap']:
        zz=z.clone()
        if key=='head':zz[ii,end,j]=0.
        elif key=='ctrl':
            ctl=z[ii,end,k].float()
            zz[ii,end,k]=(ctl-t.nn.functional.normalize(ctl,dim=-1)*z0.norm(dim=-1,keepdim=True)).to(h.dtype)
        else:
            vv=gather(v0,src)
            zz[ii,end,j]=(z0+(a[:,:,0]-a[:,:,1])[:,:,None]*(vv[:,1]-vv[:,0])[:,None]).to(h.dtype)
        pp=h+b.self_attn.o_proj(zz.flatten(2))
        res[key]=pp+b.mlp(b.post_attention_layernorm(pp))
    return baseline,res,a.cpu().numpy(),rel

def final_unit(e,b,h,mask,angles,loc,c,restore=None):
    i=c['coord'];j=c['unit']
    pp=h+b.self_attn(b.input_layernorm(h),attention_mask=mask,position_embeddings=angles,use_cache=False)[0]
    down=b.mlp.down_proj;W=down.weight
    assert float(W[i,j])==c['down_weight']
    captured=[];hook=down.register_forward_pre_hook(lambda _,args:captured.append(args[0]))
    base=pp+b.mlp(b.post_attention_layernorm(pp));hook.remove()
    assert t.equal(base,apply(b,h,mask,angles))
    y=captured[0];n=len(h);ii=t.arange(n,device=h.device)[:,None];end=loc[:,:,-1]
    def finish(u):return gather(pp+down(u),end)
    z=y[ii,end,j].clone()
    if restore is not None:
        changed=y.clone();changed[ii,end,j]=restore
        return base,{'rescue':finish(changed)},z,None
    off=y.clone();off[ii,end,j]=0.
    single=W[i,j].clone()
    try:
        W[i,j]=0.
        point=finish(y)
    finally:W[i,j]=single
    ref=gather(base,end)
    assert t.equal(ref,finish(y))
    info=t.stack([ref[:,:,i].float(),point[:,:,i].float(),z.float()*single.float()],dim=2)
    return base,{'unit':finish(off),'scalar':point},z,info.cpu().numpy()
def normalize(x):
    return t.nn.functional.normalize(x.float(),dim=-1)
def source_interventions(e,h,positions,rows,cfg):
    # Both pre-query occurrences have the same colour. Address by the order of explicit part names.
    d=h.device;n=len(rows)
    def tensor(a):return t.as_tensor(a,device=d)
    bank=gather(h,positions).float()
    names=cfg['colors']
    train=tensor([r['split']=='disc' for r in rows])
    old=tensor([names.index(r['old']) for r in rows]);new=tensor([names.index(r['new']) for r in rows])
    # Fit size and shape from discovery only. No query-end state enters these estimates.
    samples=[bank[train&(old==v)].flatten(0,1) for v in range(4)]
    prototype=t.stack([x.mean(0) for x in samples])
    within=t.stack([x.var(0,unbiased=False) for x in samples]).mean(0)
    rank=(prototype.var(0,unbiased=False)/(within+1e-6)).argsort(descending=True,stable=True)
    D=h.shape[-1];k=D//4;random_rank=t.randperm(D,device=d)
    np.savez_compressed('prototype.npz',mean=prototype.cpu().numpy(),rank=rank.cpu().numpy(),random_rank=random_rank.cpu().numpy(),
                        within=within.cpu().numpy(),sources=bank.cpu().numpy(),positions=positions.cpu().numpy())
    ii=t.arange(n,device=d);jj=t.arange(n*2,device=d)
    pos=positions.flatten();ref=h.repeat_interleave(2,dim=0);initial=ref[jj,pos].float()
    goal=prototype[new].repeat_interleave(2,0)
    arms={}
    sizes={'one':1,'small':D//16,'main':k,'half':D//2,'full':D,'randomK':k}
    for name,count in sizes.items():
        dims=(random_rank if name=='randomK' else rank)[:count]
        a=initial.clone();a[:,dims]=goal[:,dims]
        arm=ref.clone();arm[jj,pos]=a.to(h.dtype);arms[name]=arm
    size=(arms['main'][jj,pos].float()-initial).norm(dim=-1,keepdim=True)
    for s in [0,1]:
        arm=ref.clone()
        arm[jj,pos]=(initial+normalize(t.randn_like(initial))*size).to(h.dtype)
        arms['noise'+str(s)]=arm
    both=h.clone()
    both[ii[:,None],positions]=arms['main'][jj,pos].reshape(n,2,-1)
    arms['both']=both.repeat_interleave(2,dim=0)
    # Output-colour axis at the same source, not the historical P4417 implementation.
    U=e.net.lm_head.weight[cfg['color_ids']].float()*e.net.model.norm.weight.float()
    u=normalize(U[new]-U[old]).repeat_interleave(2,0)
    for tag,dose in [('axis05',.5),('axis1',1),('axis2',2),('axis4',4)]:
        a=ref.clone();a[jj,pos]=(initial+dose*size*u).to(h.dtype)
        arms[tag]=a
    return arms

def evaluate(rows,score,kl,cfg,gate,locations):
    names=cfg['colors'];n=len(rows)
    old=np.array([names.index(r['old']) for r in rows])
    new=np.array([names.index(r['new']) for r in rows])
    grid=np.arange(n)[:,None,None]
    ii=old[:,None,None];jj=new[:,None,None]
    diag=np.eye(2,dtype=bool)[None]
    def wins(x):
        a=x[:,:,:,:4];return np.where((a==a.max(-1,keepdims=True)).sum(-1)==1,a.argmax(-1),-1)
    base=score['base']
    good=(wins(base)==ii).all((1,2))
    data={};eff={}
    def metric(x):
        w=wins(x);correct=w==np.where(diag,jj,ii)
        lifted=(x[grid,np.arange(2)[None,:,None],np.arange(2)[None,None,:],jj]-
                x[grid,np.arange(2)[None,:,None],np.arange(2)[None,None,:],ii])
        target=correct[:,[0,1],[0,1]].mean(1)
        spare=correct[:,[0,1],[1,0]].mean(1)
        return dict(joint=correct.all((1,2)),hit=target,miss=1-spare,risk=spare<1,
                    D=(lifted[:,0,0]+lifted[:,1,1]-lifted[:,0,1]-lifted[:,1,0])/2,
                    target_m=lifted[:,[0,1],[0,1]].mean(1))
    score['wrong']=score['main'][:,::-1]
    address=gate['address'].argmax(2)
    expected=np.array([[r['order'],1-r['order']] for r in rows])
    selected=np.where(expected==address,np.arange(2)[None],1-np.arange(2)[None])
    score['auto']=score['main'][np.arange(n)[:,None],selected]
    kl['auto']=kl['main'][np.arange(n)[:,None],selected]
    for key,x in score.items():data[key]=metric(x)
    # Additive logit baseline: a per-target constant cannot achieve the four-answer intersection.
    for delta in [1,2,4,6,8,10,12,16,24,32]:
        y=base.copy()
        for j in range(n):
            y[j,:,:,old[j]]-=delta/2;y[j,:,:,new[j]]+=delta/2
        name='bias'+str(delta);data[name]=metric(y)
        assert not data[name]['joint'].any()
    split=np.asarray([r['split'] for r in rows])
    entities=np.array([r['e'] for r in rows])
    domain=np.array([r['g'] for r in rows])
    cal=good&(split=='disc')
    assert cal.any()
    def rate(key):return float(data[key]['hit'][cal].mean())
    controls=['both','randomK','noise0','noise1','wrong','axis05','axis1','axis2','axis4']+[x for x in data if x.startswith('bias')]
    matched=[k for k in controls if abs(rate(k)-rate('main'))<=.05]
    # Earlier power limitation retained; report both a hierarchical CI and the optimistic independent-entity bound.
    rng=np.random.default_rng(4431)
    out={}
    for sp in ['disc','confirm','lock']:
        use=split==sp;take=use&good
        assert take.any()
        es=np.unique(entities[take])
        group=np.array([take&(entities==x) for x in es])
        dom=np.array([domain[t][0] for t in group])
        unique=np.unique(dom)
        weights=np.zeros((3000,len(es)))
        w=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),3000)
        for j,v in enumerate(unique):
            keep=dom==v;count=int(keep.sum())
            weights[:,keep]=rng.multinomial(w[:,j]*count,np.ones(count)/count)
        counts=group.sum(1)
        def boot(a):
            x=group.astype(float)@a.astype(float)
            return (weights@x)/np.maximum(1,weights@counts)
        def ci(a):
            z=boot(a)
            return [float(a[take].mean()),*np.quantile(z,[.025,.975]).tolist()]
        tab={}
        for name,raw in data.items():
            tab[name]={k:float(x[take].mean()) for k,x in raw.items()}
            tab[name].update(j4=int(raw['joint'][take].sum()),all_j4=int(raw['joint'][use].sum()))
            if name in kl:
                tab[name]['protect_KL']=float(kl[name][take][:,[0,1],[1,0]].mean())
        delta=boot(data['main']['joint'])-np.stack([boot(data[k]['joint']) for k in controls]).max(0)
        loss=data['ctrl']['target_m']-data['head']['target_m']
        effect=data['main']['target_m']-data['head']['target_m']
        swap=data['main']['target_m']-data['swap']['target_m']
        rescue=data['rescue']['target_m']-data['head']['target_m']
        affected=int((group&data['main']['risk']).any(1).sum())
        # Exact one-sided interval under the independent, equal-risk entity assumption.
        left=0.;right=1.;N=len(es)
        for _ in range(60):
            p=(left+right)/2
            mass=sum(math.comb(N,j)*p**j*(1-p)**(N-j) for j in range(affected+1))
            if mass>.05:left=p
            else:right=p
        out[sp]=dict(n=int(use.sum()),eligible=int(take.sum()),entities=N,domains=len(unique),
            J4=ci(data['main']['joint']),D=ci(data['main']['D']),
            advantage=np.quantile(delta,[.025,.975]).tolist(),strongest=max(controls,key=lambda k:tab[k]['joint']),
            affected_entities=affected,entity_U95_iid=right,misrate_U95_cluster=float(np.quantile(boot(data['main']['miss']),.95)),
            matched=matched,head_margin_loss=ci(effect),head_vs_control=ci(loss),swap_loss=ci(swap),rescue_gain=ci(rescue),
            scalar_change=int((gate['info'][:,:,:,0][take]!=gate['info'][:,:,:,1][take]).sum()),arms=tab,
            mediation_gate=bool(ci(effect)[1]>0 and ci(loss)[1]>0 and ci(rescue)[1]>0),
            select_gate=bool(not cfg['selection']['diagnostic_only'] and matched and np.quantile(delta,.025)>0 and right<=.05
                             and np.quantile(boot(data['main']['miss']),.95)<=.05 and take.sum()>=.8*use.sum()))
        mt=data['nat_text']['target_m'];mh=data['nat_head']['target_m']
        anchor=expected[:,None,:]
        def source_rate(att):
            return float((att.argmax(-1)==anchor).mean((1,2))[take].mean())
        out[sp].update(natural_head=ci(mt-mh),natural_head_control=ci(data['nat_ctrl']['target_m']-mh),
            natural_swap=ci(mt-data['nat_swap']['target_m']),natural_rescue=ci(data['nat_rescue']['target_m']-mh),
            address_hits=float((address==expected)[take].mean()),head_source=source_rate(gate['att']),
            natural_source=source_rate(gate['nat_att']),
            native_scalar_changes=int((gate['nat_info'][:,:,:,0][take]!=gate['nat_info'][:,:,:,1][take]).sum()),
            natural_unit_effect=ci(mt-data['nat_unit']['target_m']),
            natural_scalar_effect=ci(mt-data['nat_scalar']['target_m']),
            unit_effect=ci(data['main']['target_m']-data['unit']['target_m']),
            scalar_effect=ci(data['main']['target_m']-data['scalar']['target_m']))
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for i,r in enumerate(rows):
            for role in (0,1):
                print(json.dumps(dict(case_id=r['family_id']+'-'+str(role),targets=[0,1],split=r['split'],role=role,
                    eligible=bool(good[i]),asked=r['parts'][role],base=r['old'],replacement=r['new'],
                    scores={k:a[i,:,role].tolist() for k,a in score.items()},position=int(locations[i,role])) ,ensure_ascii=False),file=f)
    return out


def language_step(e,layer,i,hop,state,Nmask,Nangle,Nloc,c,stat):
    # Independent natural text control. Only this arm includes the explicit update in its text.
    pending={}
    for key,x in state.items():
        for j in range(0,len(x),32):
            sl=slice(j,j+32)
            angles=tuple(u[sl] for u in Nangle)
            if i==hop and key=='text':
                y,alts,a,err=attention(e,layer,x[sl],Nmask[sl],angles,Nloc[sl],c)
                stat['att'].append(a);stat['dev'].append(err)
                for name,value in alts.items():
                    if name not in pending:pending[name]=t.empty_like(x)
                    pending[name][sl]=value
            elif i==len(e.layers)-1 and key in ('text','head'):
                restore=t.cat(stat['z'])[sl] if key=='head' else None
                y,alts,unit,info=final_unit(e,layer,x[sl],Nmask[sl],angles,Nloc[sl],c,restore)
                if key=='text':
                    stat['z'].append(unit);stat['info'].append(info)
                else:stat['removed'].append(unit)
                for name,v in alts.items():stat['extra'].setdefault(name,[]).append(v)
            else:y=apply(layer,x[sl],Nmask[sl],angles)
            x[sl]=y
    state.update(pending)

def infer_address(e,x,core,pos):
    # No question suffix or target answer. Test if two identical colour states can be
    # disambiguated with a detached mention embedding, using the known colour boundaries only.
    targets=t.stack([t.stack([e.net.model.embed_tokens.weight[ids].float().mean(0)
                              for ids in r['part_ids']]) for r in core])
    source=gather(x,pos).float()
    dot=normalize(targets)@normalize(source).transpose(1,2)
    return dot.cpu().numpy()

def execute(e,rows,cfg):
    c=cfg['selection']['candidate']; hop=c['layer'];layer0=len(e.layers)//4
    assert layer0<hop<len(e.layers)-1
    groups=[rows[j:j+2] for j in range(0,len(rows),2)]
    n=len(groups); core=rows[::2]
    h,mask,angles,loc=makebatch(e,[tree(group) for group in groups])
    N,Nmask,Nangle,Nloc=makebatch(e,[tree([r['natural'][j] for r in group]) for group in groups for j in (0,1)])
    natural_state={'text':N};del N
    stat=dict(z=[],info=[],att=[],dev=[],removed=[],extra={})
    assert t.equal(loc[:,0,:6],loc[:,1,:6])
    # The object name can contain a part name (羽毛球 / 羽毛). Match the two explicit mentions after it.
    p=t.tensor([[int(r['base'].rindex(a)>r['base'].rindex(parts[1-i])) for i,a in enumerate(parts)]
               for r in core for parts in [r['parts']]],device=h.device)
    positions=loc[:,0,2:4].gather(1,p)
    assert t.equal(p[:,0],t.tensor([r['order'] for r in core],device=h.device))
    # Positive control at input, equivalent to a lexical substitution of one colour.
    up=h.repeat_interleave(2,dim=0)
    wanted=t.tensor([cfg['color_ids'][cfg['colors'].index(r['new'])] for r in core],device=h.device)
    up[t.arange(n*2,device=h.device),positions.flatten()]=e.net.model.embed_tokens(wanted.repeat_interleave(2))
    active={'base':h,'lexical':up};del h,up
    ref,rm,rr,rl=inputs(e,rows[:48])
    err=[];att=[];saved={};srcdiag=[]
    gatevals=[];modified=[];metadata=[];gate_dest={};dev=[]
    step=40
    for i in range(len(e.layers)):
        if i==layer0:
            address=infer_address(e,active['base'],core,loc[:,0,2:4])
            active.update(source_interventions(e,active['base'],positions,core,cfg))
        with e.block(i) as layer:
            ref=apply(layer,ref,rm,rr)
            pending={}
            for name,x in active.items():
                rep=1 if name=='base' else 2
                ix=t.arange(len(x),device=x.device)//rep
                for j in range(0,len(x),step):
                    sl=slice(j,j+step);k=ix[sl]
                    m=mask[k];a=tuple(u[k] for u in angles);l=loc[k]
                    if i==hop and name=='main':
                        y,alt,prob,delta=attention(e,layer,x[sl],m,a,l,c)
                        for key,value in alt.items():
                            if key not in pending:pending[key]=t.empty_like(x)
                            pending[key][sl]=value
                        dev.append(delta);att.append(prob)
                    elif i==len(e.layers)-1 and name in ('main','head'):
                        restore=t.cat(gatevals)[sl] if name=='head' else None
                        y,alt,unit,info=final_unit(e,layer,x[sl],m,a,l,c,restore)
                        for key,value in alt.items():gate_dest.setdefault(key,[]).append(value)
                        if name=='main':gatevals.append(unit);metadata.append(info)
                        else:modified.append(unit)
                    else:y=apply(layer,x[sl],m,a)
                    x[sl]=y
            active.update(pending)
            language_step(e,layer,i,hop,natural_state,Nmask,Nangle,Nloc,c,stat)
            if i%3==0 or i in (hop,len(e.layers)-1):log('native_path',i+1,len(e.layers))
    hidden={key:gather(x,loc.repeat_interleave(1 if key=='base' else 2,0)[:,:,-1]) for key,x in active.items()}
    del x,active
    hidden.update({k:t.cat(v) for k,v in gate_dest.items()})
    hidden.update({'nat_'+k:gather(x,Nloc[:,:,-1]) for k,x in natural_state.items()})
    hidden.update({'nat_'+k:t.cat(v) for k,v in stat['extra'].items()})
    del natural_state
    base=hidden['base'].flatten(0,1)
    check=getscore(e,ref[:,-1],cfg['color_ids'])[:,:4]
    z=getscore(e,base[:48],cfg['color_ids'])[:,:4]
    rel=float((base[:48].float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
    err=float(abs(z-check).max());tie=float((z.argmax(1)==check.argmax(1)).mean())
    hidden['base']=hidden['base'].repeat_interleave(2,0)
    score={};kl={};stored={}
    for key,x in hidden.items():
        z=x.flatten(0,1);stored[key]=bits(x).reshape(n,2,2,-1)
        score[key]=getscore(e,z,cfg['color_ids']).reshape(n,2,2,6)
    # Full-vocabulary KL(base || modified) at both queries, computed on native final states.
    for j in range(0,4*n,80):
        sl=slice(j,j+80)
        r=t.log_softmax(e.logits(hidden['base'].flatten(0,1)[sl]).float(),1)
        for key,x in hidden.items():
            y=t.log_softmax(e.logits(x.flatten(0,1)[sl]).float(),1)
            kl.setdefault(key,[]).append((r.exp()*(r-y)).sum(1).cpu().numpy())
    kl={k:np.concatenate(v).reshape(n,2,2) for k,v in kl.items()}
    gates=dict(info=np.concatenate(metadata).reshape(n,2,2,3),unit=t.cat(gatevals).float().cpu().numpy().reshape(n,2,2),
         removed=t.cat(modified).float().cpu().numpy().reshape(n,2,2),att=np.concatenate(att).reshape(n,2,2,2))
    gates.update(address=address,nat_info=np.concatenate(stat['info']).reshape(n,2,2,3),
        nat_att=np.concatenate(stat['att']).reshape(n,2,2,2),nat_unit=t.cat(stat['z']).float().cpu().numpy().reshape(n,2,2),
        nat_removed=t.cat(stat['removed']).float().cpu().numpy().reshape(n,2,2))
    np.savez_compressed('query.npz',**stored)
    np.savez_compressed('trace.npz',**gates,**{'kl_'+k:v for k,v in kl.items()})
    report=evaluate(core,score,kl,cfg,gates,positions.cpu().numpy())
    report.update(model=e.folder.name,recompose=max(dev+stat['dev']),anchor_pass=rel<.03 and tie>=.97 and err<=.75,
        anchor_agreement=tie,anchor_max=err,anchor_rel=rel,mechanism_frame=cfg['selection']['frame'],
        layer=layer0,selection=cfg['selection'],restored=True,info=['coord','after_ko','scalar_direct'])
    return report,['query.npz','trace.npz','prototype.npz']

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

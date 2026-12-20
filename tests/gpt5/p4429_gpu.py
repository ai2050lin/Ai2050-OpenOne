"""P4429. Layer-streamed BF16 natural reads and explicitly separate causal experiments."""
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
        positions.append([p+W-len(tok) for p in r['positions']])
    pad=W-t.tensor([len(r['ids']) for r in cases],device='cuda')
    valid=t.arange(W,device='cuda')[None,:]>=pad[:,None]
    pos=(valid.long().cumsum(1)-1).clamp(min=0)
    mask=valid[:,None,None,:]&t.ones(W,W,dtype=t.bool,device='cuda').tril()
    h=engine.net.model.embed_tokens(ids.cuda())
    return h,mask,engine.rope(h,pos),t.tensor(positions,device='cuda')

def apply(layer,x,m,rot):
    return layer(x,attention_mask=m,position_embeddings=rot,use_cache=False)

def capture(e,b,x,mask,rot,loc,cases,cfg,trace):
    # Recreate attention weights on the query row and decompose the selected V/O paths.
    q,k,v=e.qkv(b,x,rot)
    a=((q[:,:,-1:].float()@k.float().transpose(-1,-2))*b.self_attn.scaling)
    a=a.masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1).squeeze(2)
    first=t.tensor([r['first'] for r in cases],device='cuda')
    src=loc[:,2:4]
    prob=a.gather(2,src[:,None].expand(-1,e.H,-1))
    ud=e.net.lm_head.weight[cfg['color_ids']].float()*e.net.model.norm.weight.float()
    word=cfg['colors']
    w=ud[[word.index(r['answer']) for r in cases]]-ud[[word.index(r['other']) for r in cases]]
    wo=(w@b.self_attn.o_proj.weight.float()).reshape(len(cases),e.H,128)
    vs=v.gather(2,src[:,None,:,None].expand(-1,e.H,-1,128)).float()
    vo=(vs*wo[:,:,None]).sum(-1)*prob
    trace['prob'].append(prob.cpu().numpy());trace['vo'].append(vo.cpu().numpy())
    sign=2*first.float()-1
    trace['select'].append(((prob[:,:,0]-prob[:,:,1])*sign[:,None]).mean(0).cpu().numpy())
    if b is e.layers[-1]:
        trace['w']=w

def natural(e,cases,cfg):
    pilot=cfg['stage']=='pilot'
    n=len(cases); step=192
    h,mask,rot,loc=inputs(e,cases)
    row=t.arange(n,device='cuda')
    trace=dict(prob=[],vo=[],select=[])
    fields=[]; final=[]
    if pilot:
        fields.append(bits(h[row[:,None],loc]))
    for i in range(len(e.layers)):
        with e.block(i) as b:
            if pilot:
                capture(e,b,h,mask,rot,loc,cases,cfg,trace)
                if i==len(e.layers)-1:
                    handle=b.mlp.down_proj.register_forward_pre_hook(lambda mod,args:final.append(args[0][:,-1].clone()))
            for j in range(0,n,step):
                sl=slice(j,j+step)
                angles=tuple(k[sl] for k in rot)
                h[sl]=apply(b,h[sl],mask[sl],angles)
            if pilot:
                fields.append(bits(h[row[:,None],loc]))
                if i==len(e.layers)-1:
                    handle.remove()
                    z=t.cat(final)
                    w=trace.pop('w')
                    W=b.mlp.down_proj.weight.float()
                    unit=z.float()*(w@W)
                    coord=h[:,-1].float()*w
                    j=int(unit.mean(0).argmax())
                    part=z[:,j:j+1].float()*W[:,j]*w
                    d=int(part.mean(0).argmax())
                    trace.update(unit=unit.cpu().numpy(),coord=coord.cpu().numpy(),gate=bits(z),scalar=part[:,d].cpu().numpy())
                    sel=np.array(trace['select']); l,head=map(int,np.unravel_index(sel.argmax(),sel.shape))
                    trace['field_delta_norm']=np.linalg.norm(h[:,-1].float().cpu().numpy(),axis=1)
                    candidate=dict(head=head,layer=l,unit=j,coord=d,down_weight=float(W[d,j]),unit_layer=i,
                                   attention_delta=float(sel[l,head]),mean_unit=float(unit[:,j].mean()),
                                   mean_scalar=float(part[:,d].mean()),shape=list(np.shape(fields)))
            if i%4==0 or i==len(e.layers)-1:log('layers',i+1,len(e.layers))
    extras=[]
    if pilot:
        np.savez_compressed('native.npz',fields=np.stack(fields),**trace)
        extras.append(('native.npz','native_field'))
    else:candidate=None
    # Full-vocabulary logits are reconstructable from final states and the frozen checkpoint.
    last=bits(h[:,-1])
    np.savez_compressed('query.npz',last=last)
    extras.append(('query.npz','native_field'))
    scores=[]
    for j in range(0,n,256):
        raw=e.logits(h[j:j+256,-1]).float()
        val=raw[:,cfg['color_ids']]
        score=t.cat((val,raw.logsumexp(1,keepdim=True),raw.argmax(1,keepdim=True).float()),1)
        scores.append(score.cpu().numpy())
    scores=np.concatenate(scores)
    assert np.isfinite(scores).all()
    return scores,candidate,extras

def score(cases,cfg,scores):
    from collections import defaultdict
    metrics=defaultdict(list)
    pairs=defaultdict(list)
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for r,a in zip(cases,scores,strict=True):
            target=cfg['colors'].index(r['answer']); other=cfg['colors'].index(r['other'])
            pred=cfg['colors'][int(np.argmax(a[:4]))]
            ok=bool(pred==r['answer'] and np.sum(a[:4]==max(a[:4]))==1)
            record=dict(case_id=r['case_id'],family_id=r['family_id'],text=r['text'],answer=r['answer'],
                        role=r['role'],split=r['split'],pred=pred,logits=a[:4].tolist(),actual_top1_id=int(a[5]),
                        top1=int(a[5])==cfg['color_ids'][target],margin=float(a[target]-a[other]),
                        correct=ok,logp=float(a[target]-a[4]))
            print(json.dumps(record,ensure_ascii=False),file=f)
            keys=['all',r['split'],'frame'+str(r['frame']),'group'+str(r['group'])]
            for key in keys:metrics[key].append([ok,record['top1'],float(r['first'])])
            pairs[r['case_id'].rsplit('-',1)[0]].append((ok,keys,r['family_id']))
    both=defaultdict(list); families=defaultdict(lambda:defaultdict(list))
    for seq in pairs.values():
        assert len(seq)==2
        for key in seq[0][1]:
            both[key].append(all(i[0] for i in seq))
            families[key][seq[0][2]].append(both[key][-1])
    ans={}
    for key,vals in metrics.items():
        z=np.array(vals)
        ans[key]=dict(queries=len(vals),correct=int(z[:,0].sum()),top1=int(z[:,1].sum()),
                      both=int(sum(both[key])),contexts=len(both[key]),paired_rate=float(np.mean(both[key])),
                      families=len(families[key]),all_eight=sum(len(a)==4 and all(a) for a in families[key].values()))
    return ans


def normed(x):
    return t.nn.functional.normalize(x.float(),dim=-1)

def fanout(e,b,x,mask,angles,pos,rows,cfg):
    """One head's V change, applied to the same source before both questions.
    The edit command itself uses the fixed named-target cue. It cannot read a future answer.
    No other head in the GQA group is modified.
    """
    n,width=x.shape[:2]
    cand=cfg['selection']['candidate']
    head=cand['head']; ctrl=(head+1)%e.H
    q,k,v=e.qkv(b,x,angles)
    prob=((q[:,head].float()@k[:,head].float().transpose(1,2))*b.self_attn.scaling)
    prob=prob.masked_fill(~mask[:,0],-1e20).softmax(-1)*mask[:,0]
    loc=pos[:,2:4]
    ii=t.arange(n,device='cuda')
    final=prob[ii[:,None],-1,loc]
    # Fixed extra query for the part to edit, always role 1. Route applies to BOTH suffixes.
    route=final[1::2].argmax(1).repeat_interleave(2)
    target=loc[ii,route]; opposite=loc[ii,1-route]
    assert t.equal(target[::2]-pos[::2,4],target[1::2]-pos[1::2,4])
    diff=x[ii,target][::2].float()-x[ii,target][1::2].float()
    assert diff.norm()/x[ii,target].float().norm()<.02, "prefix mismatch"
    vv=v[:,head].float()
    size=vv[ii,target].norm(dim=-1)[1::2].repeat_interleave(2)
    ud=e.net.lm_head.weight[cfg['color_ids']].float()*e.net.model.norm.weight.float()
    wo=b.self_attn.o_proj.weight[:,head*128:(head+1)*128].float()
    wanted=[cfg['colors'].index(r['edit']) for r in rows]
    slope=(ud-ud.mean(0))@wo
    direction=normed(slope[wanted])*size[:,None]
    rnd=normed(t.randn(n//2,128,device='cuda')).repeat_interleave(2,0)*size[:,None]
    assert t.equal(direction[::2],direction[1::2])
    a=prob[ii,:,target].unsqueeze(2)
    o=prob[ii,:,opposite].unsqueeze(2)
    att=(a+o)/math.sqrt(2)
    saved=[]
    def capture(_,args):
        saved.append(args[0])
    handle=b.self_attn.o_proj.register_forward_pre_hook(capture)
    baseline=apply(b,x,mask,angles)
    handle.remove()
    z=saved[0].reshape(n,width,e.H,128)
    recomposed=prob[:,-1:, :]@vv
    deviation=float((recomposed[:,0]-z[:,-1,head].float()).norm()/z[:,-1,head].float().norm())
    assert deviation<0.02
    def residual(zedit):
        pp=x+b.self_attn.o_proj(zedit.reshape(n,width,-1))
        return pp+b.mlp(b.post_attention_layernorm(pp))
    assert t.equal(residual(z),baseline)
    arms={'base':baseline}
    for key in ['ko','control','swap','write1','write4','global','wrong','random']:
        zz=z.clone()
        if key=='ko':
            zz[:,-1,head]=0
        elif key=='control':
            # Match removed norm at concatenated head output.
            zz[:,-1,ctrl]-=(normed(z[:,-1,ctrl])*z[:,-1,head].float().norm(dim=1,keepdim=True)).to(x.dtype)
        elif key=='swap':
            # Swap the two attention coefficients at the query; V and other destinations fixed.
            zz[:,-1,head]=z[:,-1,head].float()+(final[:,0]-final[:,1])[:,None]*(vv[ii,loc[:,1]]-vv[ii,loc[:,0]])
        else:
            amplitude={'global':att,'wrong':o}.get(key,a)
            vec=rnd if key=='random' else direction
            zz[:,:,head]=z[:,:,head].float()+amplitude*vec[:,None,:]*(1 if key=='write1' else 4)
        arms[key]=residual(zz)
    truth=t.tensor([0 if r['first'] else 1 for r in rows],device='cuda')
    vo=(vv[ii[:,None],loc]@wo.T)
    read=ud[[cfg['colors'].index(r['answer']) for r in rows]]-ud[[cfg['colors'].index(r['other']) for r in rows]]
    path=(vo*read[:,None]).sum(-1)*final
    info=t.cat([final,path,(final.argmax(1)==truth)[:,None].float(),route[:,None].float(),size[:,None]],dim=1)
    return arms,info.cpu().numpy(),deviation

def last_tests(e,b,x,m,rot,cfg):
    # Actual gate product, actual last-block weight, restoration before returning.
    c=cfg['selection']['candidate']; j=c['unit']; d=c['coord']
    t0=x+b.self_attn(b.input_layernorm(x),attention_mask=m,position_embeddings=rot,use_cache=False)[0]
    pp=t0[:,-1].contiguous()
    down=b.mlp.down_proj
    W=down.weight
    assert float(W[d,j])==c['down_weight']
    step=apply(b,x,m,rot)[:,-1]
    # Use a full-width recomputation of the same GEMM for clean controls.
    full=[]
    hook=down.register_forward_pre_hook(lambda _,args:full.append(args[0]))
    base=t0+b.mlp(b.post_attention_layernorm(t0))
    hook.remove()
    assert t.equal(base[:,-1],step)
    z=full[0]
    unit=z.clone()
    unit[:,-1,j]=0
    abl=pp+down(unit)[:,-1]
    mem=W[d,j].clone()
    try:
        W[d,j]=0.
        single=pp+down(z)[:,-1]
    finally:
        W[d,j]=mem
    restore=pp+down(z)[:,-1]
    assert t.equal(step,restore)
    extra={'unit':abl,'scalar':single}
    coord=step.clone();coord[:,d]=0
    extra['coord']=coord
    return extra,t.stack([z[:,-1,j].float(),step[:,d].float(),single[:,d].float(),mem.float()*z[:,-1,j].float()],dim=1).cpu().numpy()

def mechanism(e,cases,cfg):
    sel=cfg['selection']; cand=sel['candidate']
    block=cand['layer']
    assert block<len(e.layers)-1 and cand['unit_layer']==len(e.layers)-1
    n=len(cases);step=64
    t.manual_seed(cfg['seed'])
    state,mask,rot,loc=inputs(e,cases)
    active={'base':state}; del state
    paths=[]; atom=[]; dev=[]; extra={}
    for i in range(len(e.layers)):
        with e.block(i) as b:
            if i==block:
                seed=active['base']
                nexts={}
                for j in range(0,n,step):
                    sl=slice(j,j+step)
                    a,edge,err=fanout(e,b,seed[sl],mask[sl],tuple(v[sl] for v in rot),loc[sl],cases[sl],cfg)
                    for k,r in a.items():
                        if k not in nexts:nexts[k]=t.empty_like(seed)
                        nexts[k][sl]=r
                    paths.append(edge);dev.append(err)
                active=nexts
                del seed,a
            else:
                for name,x in active.items():
                    for j in range(0,n,step):
                        sl=slice(j,j+step)
                        angles=tuple(w[sl] for w in rot)
                        if i==len(e.layers)-1 and name=='base':
                            alt,diag=last_tests(e,b,x[sl],mask[sl],angles,cfg)
                            for k,a in alt.items():extra.setdefault(k,[]).append(a)
                            atom.append(diag)
                        x[sl]=apply(b,x[sl],mask[sl],angles)
            if i%4==0 or i>=block:log('mechanism',i+1,len(e.layers))
    hidden={k:x[:,-1] for k,x in active.items()}
    hidden.update({k:t.cat(v) for k,v in extra.items()})
    scores={}; fields={}
    for key,x in hidden.items():
        fields[key]=bits(x)
        chunks=[]
        for j in range(0,n,128):
            l=e.logits(x[j:j+128]).float()
            chunks.append(t.cat([l[:,cfg['color_ids']],l.logsumexp(1,keepdim=True),l.argmax(1,keepdim=True).float()],1).cpu().numpy())
        scores[key]=np.concatenate(chunks)
    path=np.concatenate(paths); atom=np.concatenate(atom)
    np.savez_compressed('mechanism.npz',path=path,atom=atom,**fields)
    result=compare(cases,cfg,scores,path,atom)
    result.update(model=e.folder.name,candidate=cand,max_recompose_rel=max(dev),restore_exact=True)
    return result,[('mechanism.npz','native_field')]

def compare(cases,cfg,scores,path,atom):
    c=cfg['colors']; N=len(cases); idx=np.arange(N)
    old=np.array([c.index(r['answer']) for r in cases])
    other=np.array([c.index(r['other']) for r in cases])
    want=np.array([c.index(r['edit']) for r in cases])
    assert np.all(want[0::2]==want[1::2])
    for dose in [1,2,4,6,8,10,12,16,20,24,32]:
        y=scores['base'].copy()
        y[idx,want]+=dose/2
        y[idx,old[1::2].repeat(2)]-=dose/2
        scores['bias'+str(dose)]=y
    def is_top(a,b):
        return (a[:,:4].argmax(1)==b)&((a[:,:4]==a[:,:4].max(1,keepdims=True)).sum(1)==1)
    base=scores['base']
    correct=is_top(base,old)
    good=correct.reshape(-1,2).all(1)
    assert np.any(good)
    margins={k:a[idx,old]-a[idx,other] for k,a in scores.items()}
    results={}; keep={}; joint={}; eligible=int(good.sum())
    for name,a in scores.items():
        assert np.isfinite(a).all()
        ok=is_top(a,old)
        flip=is_top(a,want)[1::2]
        keep[name]=ok[0::2]
        joint[name]=keep[name]&flip
        results[name]=dict(flip=int((flip&good).sum()),keep=int((keep[name]&good).sum()),
            both=int((joint[name]&good).sum()),all_joint=int(joint[name].sum()),
            mean_margin_loss=float((margins['base']-margins[name]).mean()),original_correct=int(ok.sum()))
        if not name.startswith('bias'):
            prob=np.exp(a[idx,old]-a[:,4])
            p0=np.exp(base[idx,old]-base[:,4])
            results[name]['protect_prob_mae']=float(abs(prob-p0)[::2][good].mean())
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for i,r in enumerate(cases):
            print(json.dumps(dict(case_id=r['case_id'],split=r['split'],entity=r['entity'],role=r['role'],
                text=r['text'],answer=r['answer'],requested=r['edit'],eligible=bool(good[i//2]),
                path=path[i].tolist(),atom=atom[i].tolist(),
                scores={k:a[i,:4].tolist() for k,a in scores.items()}),ensure_ascii=False),file=f)
    summary={}
    for split in ('confirm','lock','all'):
        ent=np.array([r['entity'] for r in cases[::2]])
        take=np.array([split=='all' or r['split']==split for r in cases[::2]])
        ids=np.unique(ent[take])
        cluster=np.stack([take&(ent==id_) for id_ in ids]).astype(float)
        rng=np.random.default_rng(4429)
        weights=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),3000)
        def interval(num,den):
            z=cluster@num; n=cluster@den
            a=(weights@z)/np.maximum(weights@n,1)
            return [float(z.sum()/max(1,n.sum())),*np.quantile(a,[.025,.975]).tolist()]
        comparators=[k for k in scores if k.startswith('bias') or k in ('global','wrong','random')]
        # Simultaneous upper envelope within each resample, instead of picking a weak bias.
        num=np.stack([cluster@(good&joint[k]) for k in comparators])
        n=cluster@good
        z=cluster@(good&joint['write4'])
        diff=(weights@z-(weights@num.T).max(1))/np.maximum(weights@n,1)
        ci=[float((z.sum()-num.sum(1).max())/max(1,n.sum())),*np.quantile(diff,[.025,.975]).tolist()]
        cost=interval((~keep['write4'])&good,good)
        effect=(margins['control']-margins['ko']).reshape(-1,2).mean(1)
        summary[split]=dict(clusters=len(ids),eligible=int(n.sum()),total=int(take.sum()),write4=interval(joint['write4']&good,good),
            strongest=comparators[num.sum(1).argmax()],advantage=ci,protection_loss=cost,
            selection_pass=bool(ci[1]>0 and cost[2]<=.05 and n.sum()/take.sum()>=.8),
            head_vs_control=interval(effect,np.ones_like(good)),source_accuracy=interval(path[:,4].reshape(-1,2).mean(1),np.ones_like(good)))
    return dict(arms=results,n_eligible=eligible,contexts=len(good),summary=summary,
                scalar_changed=int((atom[:,1]!=atom[:,2]).sum()),path_columns=['attn0','attn1','vo0','vo1','source_hit','edit_slot','vnorm'],
                atom_columns=['activation','coord_before','coord_after','weight_times_activation'])

def run():
    q= json.loads(Path(os.environ['AI2050_TEST_QUESTIONS']).read_text(encoding='utf8'))
    cases=q['cases']; cfg=q['design']
    assert Path.cwd().resolve()==WORK.resolve()
    log('start',0,1)
    e=Stream(q['snapshot'])
    assert all(cases[i]['context']==cases[i+1]['context'] and cases[i]['role']==0 and cases[i+1]['role']==1 for i in range(0,len(cases),2))
    if cfg['stage'] in ['pilot','natural','stress']:
        scores,candidate,extras=natural(e,cases,cfg)
        metrics=score(cases,cfg,scores)
        report=dict(metrics=metrics,candidate=candidate,mode=cfg['stage'],model=q['snapshot']['model'])
    else:
        report,extras=mechanism(e,cases,cfg)
    save(WORK/'conclusion.json',report)
    save(WORK/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important') for k,v in extras]))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    log('done',1,1)

if __name__=='__main__':
    import torch as t
    with GpuLease(),t.inference_mode():
        assert t.cuda.is_available() and t.cuda.mem_get_info()[0]>11*2**30
        run()

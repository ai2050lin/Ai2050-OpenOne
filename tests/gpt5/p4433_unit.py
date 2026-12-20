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
def field(e,rows,cfg):
    n=len(rows)//15
    trees=[]
    for j in range(n):
        g=rows[j*15:j*15+15]
        trees.append(tree(g[:6]))
        for p in range(3):
            trees.append(tree(g[6+3*p:9+3*p]*2))
    batches=[makebatch(e,trees[k:k+32]) for k in range(0,len(trees),32)]
    anchors=np.array([15*i+j for i in np.linspace(0,n-1,8,dtype=int) for j in [0,4,6,10,13,14]])
    ref,rm,rr,rl=inputs(e,[rows[k] for k in anchors])
    traces=[];saved={};features=[];att=[]
    arms=[];old=t.tensor([cfg['colors'].index(r['old']) for r in rows[::15]],device='cuda')
    new=t.tensor([cfg['colors'].index(r['new']) for r in rows[::15]],device='cuda')
    for layer in range(40):
        if layer==10:
            source=t.cat([gather(x[::4],l[::4,0,:3]) for x,m,a,l in batches])
            data=source[:72].float()
            by=[data[old[:72]==i].flatten(0,1) for i in range(4)]
            mean=t.stack([r.mean(0) for r in by])
            score=mean.var(0,unbiased=False)/(1e-6+t.stack([r.var(0,unbiased=False) for r in by]).mean(0))
            rank=score.argsort(descending=True,stable=True)[:e.width//4]
            saved.update(proto=mean.cpu().numpy(),rank=rank.cpu().numpy(),source=bits(source[:8]))
            offset=0
            for x,m,a,l in batches:
                ix=t.arange(len(x)//4,device='cuda').repeat_interleave(3)
                idx=t.arange(len(ix),device='cuda')
                dst=x[4*ix].clone();loc=l[4*ix,0,:3]
                pos=loc[idx,idx%3]
                dst[idx[:,None],pos[:,None],rank]=mean[new[ix+offset]][:,rank].to(x.dtype)
                arms.append([dst,m[4*ix],tuple(v[4*ix] for v in a),l[4*ix]])
                offset+=len(x)//4
            assert offset==n
        with e.block(layer) as b:
            ref=apply(b,ref,rm,rr)
            for kind,part in enumerate([batches,arms]):
                for j,B in enumerate(part):
                    x,m,a,l=B
                    if layer==39:
                        handles=[]
                        ends=l[:,:,-1]
                        def record(name):
                            def hook(_,args):pending[name]=gather(args[0],ends)
                            return hook
                        pending={}
                        handles.append(b.post_attention_layernorm.register_forward_pre_hook(record('r')))
                        handles.append(b.mlp.down_proj.register_forward_pre_hook(record('z')))
                    B[0]=apply(b,x,m,a)
                    if layer==39:
                        for h in handles:h.remove()
                        pending['h']=gather(B[0],ends)
                        if kind==0:features.append(pending)
                        else:att.append(pending)
            traces.append(bits(gather(batches[0][0][:4],batches[0][3][:4,0,-1])))
            if layer==39:
                def pack(k):
                    first=t.cat([d[k] for d in features]).reshape(n,4,6,-1)
                    second=t.cat([d[k][:,:3] for d in att]).reshape(n,9,-1)
                    return t.cat([first[:,0],first[:,1:,:3].reshape(n,9,-1),second],1)
                y=pack('h');z=pack('z');r=pack('r')
                del pending,features,att,batches,arms
                v=y[anchors//15,anchors%15]
                rel=float((v.float()-ref[:,-1].float()).norm()/ref[:,-1].float().norm())
                flat=e.logits(ref[:,-1])[:,cfg['answers']].float()
                baseline=e.logits(v)[:,cfg['answers']].float()
                diff=float(abs(flat-baseline).max())
                ok=float((flat[:,:4].argmax(1)==baseline[:,:4].argmax(1)).float().mean())
                # For tag questions compare the actual four tag candidates.
                focus=t.tensor((anchors%15>=3)&(anchors%15<6),device='cuda')[:,None]
                def choose(u):return t.where(focus,u[:,4:],u[:,:4]).argmax(1)
                agreement=float((choose(flat)==choose(baseline)).float().mean())
                saved.update(anchors=anchors,flat=flat.cpu().numpy(),ordinary=baseline.cpu().numpy(),layers=np.stack(traces))
                meta=dict(anchor_rel=rel,anchor_max=diff,anchor_agreement=agreement,
                    anchor_pass=rel<.03 and diff<=.75 and agreement>=.95)
                W=b.mlp.down_proj.weight
            if layer%3==0 or layer==39:log('layers',layer+1,40)
    return r,z,y,W,saved,meta

def interventions(e,r,z,h,W,saved,cfg):
    n=len(r);r=r.flatten(0,1);z=z.flatten(0,1);h=h.flatten(0,1)
    unit=611
    U=e.net.lm_head.weight[cfg['answers']];gain=e.net.model.norm.weight
    norm=W.float().norm(dim=0)
    rms=z[:72*24].float().square().mean(0).sqrt()
    vec=t.stack([rms,norm],1)
    distance=((vec.clamp_min(1e-8)/vec[unit]).log().square().sum(1))
    distance[unit]=t.inf
    matches=distance.argsort(stable=True)[:8].tolist()
    color=U[:4].float()*gain.float()
    w=W[:,unit].float()
    rank=((color-color.mean(0))*w).square().sum(0).argsort(descending=True,stable=True)[:64]
    rand=t.randperm(e.width,device='cuda')[:64]
    mean=z[:72*24,unit].float().mean().to(z.dtype)
    selection=dict(controls=matches,top64=rank.tolist(),random64=rand.tolist(),constant=float(mean))
    if 'frozen' in cfg:assert selection==cfg['frozen']
    saved.update(column=bits(W[:,[unit]+matches]),unit_value=bits(z[:,[unit]+matches]),
                 activity_norm=vec.cpu().numpy(),U=bits(U),gamma=bits(gain))
    results={};stats={}
    def save_scores(key,y,fp=False):
        if fp:
            a=y*t.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)
            v=(a*gain.float())@U.float().T
        else:
            v=t.nn.functional.linear(e.net.model.norm(y),U).float()
        results[key]=v.reshape(n,24,8).cpu().numpy()
    def evaldown(v):return r+t.nn.functional.linear(v,W)
    save_scores('base',h)
    native=evaldown(z)
    save_scores('replay',native)
    stats['replay_max']=float(abs(results['base']-results['replay']).max())
    assert stats['replay_max']<=.75
    # All downstream edits use this identical final down-projection kernel.
    for i,j in enumerate([unit]+matches):
        altered=z.clone();altered[:,j]=0
        out=evaldown(altered)
        if not i:erased=out
        save_scores('unit' if not i else 'm'+str(i),out)
    a=z[:,unit].reshape(n,24);pooled=a.clone()
    for start in range(0,24,3):
        pooled[:,start:start+3]=a[:,start:start+3].float().mean(1,keepdim=True).to(z.dtype)
    for k,value in [('constant',mean),('pooled',pooled.flatten()),('rotate',a.reshape(-1,3).roll(1,1).flatten())]:
        altered=z.clone();altered[:,unit]=value
        save_scores(k,evaldown(altered))
    for k,idx,j in [('scalar',[4543],unit),('other',[4543],180),('top64',rank,unit),('random64',rand,unit),
                      ('restore64',rank,unit)]:
        old=W[:,j].clone()
        try:
            if k=='restore64':W[:,j]=0;W[idx,j]=old[idx]
            else:W[idx,j]=0
            save_scores(k,evaldown(z))
        finally:W[:,j]=old
    assert t.equal(evaldown(z),native)
    log('ablation',1,3)
    t.backends.cuda.matmul.allow_tf32=False
    before=r.float()+t.nn.functional.linear(z.float(),W.float())
    save_scores('fpbase',before,True)
    save_scores('fpunit',before-z[:,unit,None].float()*w,True)
    lift=(color@w).cpu().numpy()
    stats.update(restored=True,lift=lift.tolist(),matching=vec[[unit]+matches].tolist())
    log('fp32',2,3)
    K=[]
    for j in range(0,len(r),64):
        def prob(y):return t.log_softmax(e.logits(y[j:j+64]).float(),-1)
        p=prob(native);q=prob(erased)
        K.append(t.stack([(p.exp()*(p-q)).sum(-1),p.argmax(1),q.argmax(1)],1).cpu().numpy())
        if j%2048==0:log('vocab',j+len(K[-1]),len(r))
    saved.update(full=np.concatenate(K).reshape(n,24,3),**results)
    return selection,stats,results,a.float().cpu().numpy()
def summarize(rows,cfg,values,activation,full):
    g=rows[::15];n=len(g)
    c=cfg['colors'];tc=cfg['tags']
    old=np.array([c.index(x['old']) for x in g])
    new=np.array([c.index(x['new']) for x in g])
    tags=np.array([[tc.index(v) for v in x['tags']] for x in g])
    split=np.array([x['split'] for x in g])
    take=np.array([x['cluster'] for x in g])
    diag=np.eye(3,dtype=bool).flatten()
    y=np.where(diag[None],new[:,None],old[:,None])
    Y=np.concatenate((old[:,None].repeat(3,1),tags,y,y),1)
    def predict(a):
        x=a[:,:,:4].copy();x[:,3:6]=a[:,3:6,4:]
        return np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
    pred={key:predict(a) for key,a in values.items()}
    eligible=(pred['base'][:,:3]==Y[:,:3]).all(1)
    info={}
    ids=list(values)
    with open('case_results.jsonl','w',encoding='utf8') as f:
        for i in range(n):
            for j,r in enumerate(rows[i*15:i*15+15]):
                idx=[j] if j<6 else [j,j+9]
                print(json.dumps(dict(case_id=r['case_id'],out_index=idx,y=Y[i,idx].tolist(),
                    pred=[[int(pred[k][i,u]) for k in ids] for u in idx]),separators=(',',':')),file=f)
    for s in dict.fromkeys(split):
        m=split==s;keep=m&eligible
        count=int(keep.sum())
        sub=dict(n=int(m.sum()),eligible=count,natural_count=int((pred['base'][m,6:15]==y[m]).all(1).sum()),
            edited_target=float((pred['base'][m,15:][:,diag]==y[m][:,diag]).mean()),arms={})
        info[str(s)]=sub
        if count==0:continue
        blocks=np.array([np.flatnonzero(take==v) for v in np.unique(take[m])])
        assert blocks.shape[1]==12
        rnd=np.random.default_rng(4433).integers(0,len(blocks),(3000,len(blocks)))
        def boot(a):
            denom=keep[blocks].sum(1)[rnd].sum(1)
            assert denom.min()>0
            return (a*keep)[blocks].sum(1)[rnd].sum(1)/denom
        def ci(v):return np.quantile(v,[.025,.975]).tolist()
        for label,start in [('written',15),('natural',6)]:
            ps={k:v[:,start:start+9] for k,v in pred.items()}
            good={k:p==y for k,p in ps.items()}
            joint={k:v.all(1) for k,v in good.items()}
            safe={k:v[:,~diag].mean(1) for k,v in good.items()}
            tab={}
            for k,v in good.items():
                safe0=good['replay'][keep][:,~diag];safe1=v[keep][:,~diag]
                tab[k]=dict(j9=int(joint[k][keep].sum()),off=int((~safe1).sum()),
                    lost=int((safe0&~safe1).sum()),fixed=int((~safe0&safe1).sum()),target=int(v[keep][:,diag].sum()))
            ctr=['m'+str(k) for k in range(1,9)]
            def effect(series):
                base=boot(series['replay']);unit=boot(series['unit'])
                weakest=np.stack([boot(series[k]) for k in ctr]).min(0)
                return dict(vs_intact=ci(base-unit),vs_worst=ci(weakest-unit),
                    adverse=bool(min(ci(base-unit)[0],ci(weakest-unit)[0])>0))
            by_color={}
            for j,name in enumerate(c):
                f=keep&(old==j)
                if not f.any():continue
                by_color[name]=[int(f.sum()),*[int((~good[k][f][:,~diag]).sum()) for k in ['replay','unit','constant','pooled']],
                   float(activation[f,start:start+9][:,~diag].mean())]
            a=activation[keep,start:start+9]
            sub[label]=dict(arms=tab,joint=effect(joint),protect=effect(safe),old=by_color,
                activation=[float(a[:,diag].mean()),float(a[:,~diag].mean())],
                kl=float(full[keep,start:start+9,0].mean()),flip=int((full[keep,start:start+9,1]!=full[keep,start:start+9,2]).sum()))
        for k,p in pred.items():
            sub['arms'][k]=[int((p[m,:3]==Y[m,:3]).sum()),int((p[m,3:6]==tags[m]).sum())]
        sub['tag_kl']=float(full[m,3:6,0].mean())
    return info,ids

def execute(e,rows,cfg):
    assert e.folder.name=='Qwen3-14B' and len(e.layers)==40
    r,z,y,W,saved,meta=field(e,rows,cfg)
    selection,stats,values,act=interventions(e,r,z,y,W,saved,cfg)
    report,order=summarize(rows,cfg,values,act,saved['full'])
    np.savez_compressed('path.npz',**saved)
    p=report['disc']
    calibrated=bool(p['eligible']>=.8*p['n'] and p['natural_count']>=.65*p['n'] and p['edited_target']>=.70)
    success=cfg.get('primary_valid',False) and calibrated and meta['anchor_pass'] and all(
      report[s].get('written',{}).get(k,{}).get('adverse',False) for s in ('confirm','lock') for k in ('joint','protect'))
    log('report',3,3)
    return dict(metrics=report,selection=selection,checks=stats,calibrated=calibrated,
          gate=bool(success),prediction_order=order,**meta),['path.npz']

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

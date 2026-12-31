"""P4790. GlmForCausalLM has pre-MLP RMSNorm and direct residual addition."""
from p4790_panel import *
from p4790_cross import crossdesign
from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from p4787_retry import cache_weights,Past,progress,logits
from research_models import run_serial
import traceback,platform,psutil,os
MAX=18
def patch(b,z,base,g,data,traces,y):
    w=b.mlp.down_proj.weight
    ids=g[0];parts=gpu(traces['z0'])[:2,:,gpu([traces['keep'].tolist().index(i)for i in cpu(ids)])]
    gate,up=parts
    val=z[:,ids]@w[:,ids].T;own=val[base]
    ctrl=z[:,g[1]]@w[:,g[1]].T
    idx=gpu([d['source'] if d['source'] is not None else d['seq']for d in data])
    actions=np.array([d['arm'] for d in data])
    test=lambda k:gpu(actions==k)
    out=val[idx].clone()
    out[test('active')]=ctrl[base[test('active')]]
    for key,m in [('gate',gate[idx]*up[base]),('up',gate[base]*up[idx])]:
        q=test(key)
        if q.any():out[q]=m[q]@w[:,ids].T
    norm=own.norm(dim=1,keepdim=True)
    scale=norm/out.norm(dim=1,keepdim=True).clamp_min(1e-12)
    matched=out*scale
    err=float(((matched.norm(dim=1,keepdim=True)-norm).abs()/(1+norm)).max())
    assert err<1e-4
    change=matched-own
    change[test('active')]=-matched[test('active')]
    change[test('off')]=-own[test('off')]
    change[test('raw')]=0
    assert type(b).__name__=='GlmDecoderLayer' and not hasattr(b,'post_mlp_layernorm')
    effect=change.clone()
    effect[test('legacy')]=-own[test('legacy')]
    assert effect[test('raw')].abs().max()==0
    # Independent direct recomputation with exactly nine z entries zeroed.
    zz=z[:12].clone();zz[:,ids]=0
    check=float((b.mlp.down_proj(zz)-(y[:12]-val[:12])).abs().max())
    assert check<.01,check
    traces.update(own=cpu(norm[:,0]),scale=cpu(scale[:,0]),delta=cpu(effect.norm(dim=1)),before=cpu(change.norm(dim=1)),controlError=np.array(err),directError=np.array(check),downOutput=cpu(y))
    return effect
@t.no_grad()
def work(doc):
    rows=read(R/'panel.json');data=design(rows);D=doc['model']['blocks'];target=D-4
    tok=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    cache=cache_weights()
    def take(v):return s.load(v) if isinstance(v,str)else v.cuda().float()
    x,p=runner.inputs(doc['seq']);W=s.W
    base=gpu([r['seq']for r in data]);active=np.arange(len(data));origin=base.clone()
    rot=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()(x,ar(W+MAX)[None])
    kv={};checks=[];traces={};ctx={}
    mask=gpu([[k in span for k in range(W)]for span in doc['spans']]).float()
    # History rows index distinct early prefixes; gather by parent, then fan out after target.
    first='model.layers.36.'
    pairs=doc['shared']+[i+s.net.config.intermediate_size for i in doc['shared']]
    proj=s.load(first+'mlp.gate_up_proj.weight',t.tensor(pairs))*s.load(first+'post_attention_layernorm.weight')[None]
    loc0=x[ar(len(x)),p]
    projected=[loc0@proj.T]
    for step in range(MAX):
        if step:
            keys=[(data[i]['seq'],*data[i]['tokens'][:step])for i in active]
            look={};reps=[];inv=[]
            for k,key in enumerate(keys):
                if key not in look:look[key]=len(look);reps.append(k)
                inv.append(look[key])
            reps=gpu(reps);inv=gpu(inv);parent=origin[reps]
            pos=p[base[gpu(active)]];earlypos=pos[reps]
            tokens=t.tensor([data[int(active[k])]['tokens'][-1]for k in cpu(reps)])
            x=s.load('model.embed_tokens.weight',tokens)[:,None]
            if step==1:
                refs=[k for k,d in enumerate(data) if d['arm']=='raw'][:8]
                rr=[doc['seq'][data[k]['seq']]+data[k]['tokens'] for k in refs]
                lens=gpu([len(v)-1 for v in rr])
                ref=s.load('model.embed_tokens.weight',t.tensor([v+[0]*(W+1-len(v))for v in rr]))
        for j,b in enumerate(s.net.model.layers):
            b.load_state_dict({k:take(v)for k,v in cache[j].items()},assign=True)
            if step==1:ref=b(ref,position_embeddings=tuple(a[:,:W+1]for a in rot),use_cache=False)
            if j==target:zs=[];inputm=[]
            if step==1 and j in (0,8,14,target):
                traces['next'+str(j)]=cpu(x[:,0][:8])
            if not step and j in (0,8,14,target):
                traces['h'+str(j)]=cpu(t.stack([((mask/mask.sum(1,keepdim=True))[:,None]@x).squeeze(1),x[ar(len(x)),p]]))
            if step:
                order=parent if j<=target else later
                pp=earlypos if j<=target else pos
                prev=kv.pop(j)
            mem=[];attRows=[];mlpRows=[]
            if not step and j<=target:entry=x[ar(len(x)),p]
            for start in range(0,len(x),96 if step else 32):
                sl=slice(start,start+(96 if step else 32));h=x[sl];i=ar(len(h))
                hooks=[]
                if not step and j<=target:
                    hooks.append(b.self_attn.register_forward_hook(lambda m,args,o:attRows.append(o[0][i,p[sl]])))
                    if j==target:hooks.append(b.mlp.register_forward_hook(lambda m,args,o:mlpRows.append(o[i,p[sl]])))
                if j==target:
                    loc=0 if step else p[sl]
                    hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:zs.append(args[0][i,loc])))
                    hooks.append(b.mlp.register_forward_pre_hook(lambda m,args:inputm.append(args[0][i,loc])))
                if not step:
                    past=Cache();att=None;emb=s.rot
                else:
                    ids=order[sl].cpu()
                    past=Past(tuple(v[ids].cuda()for v in prev))
                    pe=pp[sl];emb=tuple(z[0,pe+step,None,:]for z in rot)
                    att=t.cat([ar(W)[None]<=pe[:,None],t.ones(len(h),step,dtype=t.bool,device='cuda')],1)[:,None,None]
                try:h.copy_(b(h,position_embeddings=emb,past_key_values=past,attention_mask=att,use_cache=False))
                finally:
                    for hook in hooks:hook.remove()
                mem.append(tuple(u.cpu()for u in past.full))
                del past
            if step:del prev
            kv[j]=tuple(t.cat(z)for z in zip(*mem));del mem
            if not step and j<=target:
                attAdd=t.cat(attRows);projected.append(attAdd@proj.T)
                if j<target:projected.append((x[ar(len(x)),p]-entry-attAdd)@proj.T)
                else:
                    rms=((entry+attAdd).square().mean(1,keepdim=True)+b.post_attention_layernorm.variance_epsilon).sqrt()
                    traces.update(components=cpu(t.stack(projected,1)),rms=cpu(rms))
            if j==target:
                z=t.cat(zs);u=t.cat(inputm)
                if not step:
                    g=(gpu(doc['shared']),gpu(doc['ctrl']))
                    keep=t.unique(t.cat([v.flatten()for v in g]))
                    traces['keep']=cpu(keep)
                if hasattr(b.mlp,'gate_up_proj'):
                    gate,up=b.mlp.gate_up_proj(u).chunk(2,dim=-1)
                else:gate=b.mlp.gate_proj(u);up=b.mlp.up_proj(u)
                if not step:
                    actual=t.cat([gate[:,g[0]],up[:,g[0]]],1)
                    traces['rawGU']=cpu(actual)
                    err=float((t.stack(projected,1).sum(1)/rms-actual).abs().max())
                    assert err<.01,err
                gate=t.nn.functional.silu(gate)
                err=float((gate*up-z).abs().max());checks.append(err);assert err<.03,err
                traces[f'z{step}']=cpu(t.stack([gate[:,keep],up[:,keep],z[:,keep]]))
                traces[f'index{step}']=np.stack([active,cpu(inv if step else base)])
                if not step:
                    pos=p[base];expanded=x[base]
                    expanded[ar(len(data)),pos]=expanded[ar(len(data)),pos]+patch(b,z,base,g,data,traces,t.cat(mlpRows))
                    x=expanded;del expanded
                else:
                    x=x[inv]

                del zs,z,u,inputm,up,gate
            b.to_empty(device='meta')
            if not step and j==target:
                t.cuda.empty_cache()
            if not step and j%8==7:progress(10+int(14*(j+1)/D),'prefill B'+str(j))
        if step==1:
            err=float((ref[ar(len(refs)),lens]-x[gpu(refs),0]).abs().max())
            checks.append(err);assert err<.1,err
            del ref
        last=x[ar(len(x)),0 if step else pos]
        if not step:
            head=s.load('lm_head.weight',list(doc['labels'].values()))
        traces[f'labels{step}']=cpu(s.net.model.norm(last)@head.T)
        vals,ids,den=logits(last)
        if not step:
            # Inspect actual competing tokens on the entire vocabulary, including the raw and knockout winners for each matched arm.
            short=np.array([[int(ids[j,0]),int(ids[j,1])] for j in range(len(data))])
            cols=np.unique(short)
            lin=s.net.model.norm(last)@s.load('lm_head.weight',cols.tolist()).T
            traces['competitors']=cols;traces['scores']=cpu(lin)
            assert float(abs(traces['scores'][np.arange(len(data)),np.searchsorted(cols,ids[:,0])]-vals[:,0]).max())<.01
        nextids=[]
        for a,k in enumerate(active):
            r=data[k]
            if not r['stop']:
                v=int(ids[a,0]);eos=s.net.config.eos_token_id
                r['tokens'].append(v);r['logit'].append(float(vals[a,0]));r['lp'].append(float(vals[a,0]-den[a]));r['rival'].append([int(ids[a,1]),float(vals[a,1])])
                r['text']=tok.decode(r['tokens'],skip_special_tokens=True)
                if not step:r['lead']=r['text']
                if v in (eos if isinstance(eos,list)else [eos]):r['stop']='EOS'
                elif re.search(r'[.!?。？！]|\n',r['text'].lstrip()):r['stop']='boundary'
                elif step==MAX-1:r['stop']='limit'
            if step==0 or not r['stop']:nextids.append(a)
        active=active[nextids];later=gpu(np.array(nextids,dtype=np.int64));origin=(inv if step else base)[later]
        del x
        progress(24+int(74*(step+1)/MAX),f'token {step+1}/{MAX} remaining {len(active)}')
        if step in (0,1,5,10,15):write(s.out/'partial.json',data)
        if not len(active):break
    write(s.out/'outputs.json',data)
    (s.out/'partial.json').unlink(missing_ok=True)
    np.savez(s.out/'trace.npz',**traces)
    write(s.out/'audit.json',dict(checks=checks,steps=step+1,n=len(data)))
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4790);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4790,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            work(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if 'cross' in sys.argv:
        R=R/'cross';design=crossdesign
    else:design=screen
    go('glm')

"""P4788. Free continuation, separate expression and lexical decision interventions."""
from p4788_panel import *
from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from p4787_retry import cache_weights,Past,progress,logits
from research_models import run_serial
import traceback,platform,psutil,os
MAX=18
def lock(z,w,rows,doc):
    # Discovery only. Look for differentially active units whose native Down column favors
    # the corresponding reference over alternatives in that attribute. No test target readout.
    scores=[];control=[];fit=[];directions=[]
    for a in range(3):
        ix=[r['id']for r in rows if r['split']=='fit'and r['task']==a]
        fit.extend(ix)
        y=z[:2*len(rows)].view(len(rows),2,-1)[ix]
        y=y-y.mean(0,keepdim=True)
        head=s.load('lm_head.weight',[doc['labels'][rows[i]['value']]for i in ix])
        d=(head-head.mean(0))@w
        scores.append((y.mean(1)*d).mean(0));directions.append(cpu(d))
    scores=t.stack(scores)
    groups=scores.topk(64,dim=1).indices
    zfit=z[:2*len(rows)].view(len(rows),2,-1)[fit]
    rms=cpu(zfit.square().mean((0,1)).sqrt()*w.norm(dim=0))
    oldgroup=np.load(old/s.tag/'lock.npz')['groups']
    for g in cpu(groups):
        used=set(cpu(groups).flatten().tolist())|set(oldgroup.flatten().tolist())
        chosen=[]
        for u in g:
            v=next(int(j)for j in np.argsort(abs(rms-rms[u])) if j not in used)
            chosen.append(v);used.add(v)
        control.append(chosen)
    np.savez(s.out/'lock.npz',scores=cpu(scores),groups=cpu(groups),rms=rms,ctrl=control,old=oldgroup,fit=fit,
          zfit=cpu(zfit),norm=cpu(w.norm(dim=0)),read=np.concatenate(directions))
    write(s.out/'lock.json',dict(sha=sha(s.out/'lock.npz'),time=time.strftime('%F %T')))
    return groups,gpu(control),gpu(oldgroup)
def patch(b,z,idx,v,g,data,rows,step,tests,active,ctx,traces):
    groups,ctrl,prior=g;w=b.mlp.down_proj.weight
    dx=t.zeros_like(v[:,0])
    # step=1 is available for all donors. Store the unmodified Step 1 z by natural trajectory.
    for a in range(3):
        if step==1:
            ctx[a]=z[:,groups[a]][idx]
        u=[];act=[];source=[]
        for j,i in enumerate(active):
            d=data[i];r=rows[d['row']]
            if r['task']!=a:continue
            key=d['arm']
            if step:
                if not ready(d,r):continue
                d['trigger']=step
                if key in ('open','natural'):continue
                if 'source'in d:
                    src=data[d['source']]
                    if suffix(a,src.get('lead','')):d['applied']=True
                    else:key='both'
            elif key not in ['open','both','energy','self','same','second','other']:continue
            u.append(j);act.append(key);source.append(d.get('source',0))
        if not u:continue
        j=gpu(u);actions=np.array(act)
        def part(ids):return z[:,ids][idx[j]]@w[:,ids].T
        own=part(groups[a]);ct=part(ctrl[a])
        ct=t.nn.functional.normalize(ct,dim=-1)*own.norm(dim=-1,keepdim=True)
        err=float(((ct.norm(dim=-1)-own.norm(dim=-1)).abs()/(1+own.norm(dim=-1))).max())
        tests.append(err);assert err<.0001
        out=-own
        def put(keys,val):
            m=gpu(np.isin(actions,keys));out[m]=val[m]
        put(['energy','lateEnergy'],-ct)
        if step:
            put(['old'],-part(prior[a]))
            put(['self','same','second','other'],ctx[a][gpu(source)]@w[:,groups[a]].T-own)
        dx[j]=out
    traces[f'dose{step}']=cpu(dx.norm(dim=-1))
    return v+dx[:,None]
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
                refs=[k for k,d in enumerate(data) if d['arm']=='natural'][:8]
                rr=[doc['seq'][data[k]['seq']]+data[k]['tokens'] for k in refs]
                lens=gpu([len(v)-1 for v in rr])
                ref=s.load('model.embed_tokens.weight',t.tensor([v+[0]*(W+1-len(v))for v in rr]))
        for j,b in enumerate(s.net.model.layers):
            b.load_state_dict({k:take(v)for k,v in cache[j].items()},assign=True)
            if step==1:ref=b(ref,position_embeddings=tuple(a[:,:W+1]for a in rot),use_cache=False)
            if j==target:zs=[];inputm=[]
            if step==1 and j in (0,8,14,target):
                traces['next'+str(j)]=cpu(x[:,0])
            if not step and j in (0,8,14,target):
                traces['h'+str(j)]=cpu(t.stack([((mask/mask.sum(1,keepdim=True))[:,None]@x).squeeze(1),x[ar(len(x)),p]]))
            if step:
                order=parent if j<=target else later
                pp=earlypos if j<=target else pos
                prev=kv.pop(j)
            mem=[]
            for start in range(0,len(x),96 if step else 32):
                sl=slice(start,start+(96 if step else 32));h=x[sl];i=ar(len(h))
                hooks=[]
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
            if j==target:
                z=t.cat(zs);u=t.cat(inputm)
                if not step:
                    g=lock(z,b.mlp.down_proj.weight,rows,doc)
                    keep=t.unique(t.cat([v.flatten()for v in g]))
                    traces['keep']=cpu(keep)
                if hasattr(b.mlp,'gate_up_proj'):
                    gate,up=b.mlp.gate_up_proj(u).chunk(2,dim=-1)
                else:gate=b.mlp.gate_proj(u);up=b.mlp.up_proj(u)
                gate=t.nn.functional.silu(gate)
                err=float((gate*up-z).abs().max());checks.append(err);assert err<.03,err
                traces[f'z{step}']=cpu(t.stack([gate[:,keep],up[:,keep],z[:,keep]]))
                traces[f'index{step}']=np.stack([active,cpu(inv if step else base)])
                if not step:
                    pos=p[base];expanded=x[base]
                    expanded[ar(len(data)),pos]=patch(b,z,base,expanded[ar(len(data)),pos][:,None],g,data,rows,0,checks,active,ctx,traces)[:,0]
                    x=expanded;del expanded
                else:
                    x=x[inv]
                    x=patch(b,z,inv,x,g,data,rows,step,checks,active,ctx,traces)
                del zs,z,u,inputm,up,gate
            b.to_empty(device='meta')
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
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4788);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4788,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])

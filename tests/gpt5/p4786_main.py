"""P4786. Natural fields and held-out last-position MLP interventions."""
from p4747_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,record
from p4726_run import step
from p4667_run import Cache
from p4786_panel import *
import importlib
import torch.nn.functional as F
def pool(x,m):
    return (m.float()[:,None]@x).squeeze(1)/m.sum(1,keepdim=True)
def process(b,x,p,N,A,deep,later,audit):
    layer=b.self_attn;net=importlib.import_module(layer.__module__)
    kvs=[];paths=[];zs=[];mlps=[];cuts=[];raw=[];clean=[]
    for start in range(0,len(p),40):
        sl=slice(start,start+40);h=x[sl];end=p[sl];j=ar(len(h));m=N[sl];a=A[sl]
        startval=h[j,end];pre=b.input_layernorm(startval)
        q=layer.q_proj(pre).view(len(h),-1,1,layer.head_dim)
        q=getattr(layer,'q_norm',lambda v:v)(q)
        q=net.apply_rotary_pos_emb(q,q,*(a1[0,end][:,None] for a1 in s.rot))[0]
        hooks=[];cache=Cache();got=[]
        hooks.append(layer.o_proj.register_forward_pre_hook(lambda mod,i:got.append(i[0][j,end])))
        if deep:
            hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda mod,i:zs.append(i[0][j,end])))
            hooks.append(b.mlp.register_forward_hook(lambda mod,i,o:mlps.append(o[j,end])))
        try:h.copy_(b(h,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
        finally:
            for hook in hooks:hook.remove()
        k,v=cache.full
        if later:kvs.append((k,v))
        expand=lambda u:u.repeat_interleave(layer.num_key_value_groups,dim=1)
        score=t.einsum('bhd,bhwd->bhw',q[:,:,0],expand(k))*layer.scaling
        prob=score.masked_fill((ar(s.W)[None]>end[:,None])[:,None],-t.inf).softmax(-1)
        val=expand(v)
        def contribution(mask):
            u=prob*mask[:,None]
            return u.sum(-1),t.einsum('bhw,bhwd->bhd',u,val)
        mass,fromN=contribution(m);amass,fromA=contribution(a)
        head=t.einsum('bhw,bhwd->bhd',prob,val)
        audit.append((head.flatten(1)-got[0]).abs().max())
        # Signed components sum to the full head energy.
        if deep:
            post=getattr(b,'post_self_attn_layernorm',lambda x:x)
            def calc(a):
                u=startval+post(layer.o_proj(a.flatten(1)))
                m=b.post_attention_layernorm(u)
                if hasattr(b.mlp,'gate_up_proj'):
                    g,r=b.mlp.gate_up_proj(m).chunk(2,dim=-1)
                    return u,b.mlp.activation_fn(g),r
                return u,t.nn.functional.silu(b.mlp.gate_proj(m)),b.mlp.up_proj(m)
            clean.append(t.stack(calc(head)[1:]))
            v,g,u=calc(head-fromN)
            cuts.append(v);raw.append(t.stack([g,u]))
        paths.append(t.stack([mass,amass,prob[j,:,end],fromN.norm(dim=-1),fromA.norm(dim=-1),
                     head.norm(dim=-1),(head*fromN).sum(-1),(head*fromA).sum(-1)],-1))
    return cpu(t.cat(paths)),tuple(t.cat(x)for x in zip(*kvs)) if later else None,(t.cat(zs),t.cat(mlps),t.cat(cuts),t.cat(raw,1),t.cat(clean,1))if deep else None

def intervene(b,last,extra,rows):
    z,orig,cut,raw,clean=extra
    w=b.mlp.down_proj.weight;post=getattr(b,'post_mlp_layernorm',lambda v:v)
    task=gpu([r['task']for r in rows]);fit=gpu([r['split']=='fit'and not r['f']for r in rows])
    scale=w.norm(dim=0)
    scores=t.stack([z[fit&(task==j)].std(dim=0)*scale for j in range(3)])
    rms=z[fit].square().mean(0).sqrt()*scale
    rel=scores/scores.square().mean(1,keepdim=True).sqrt()
    shared=rel.amin(0).topk(24).indices
    rel[:,shared]=-1
    groups=rel.topk(24).indices
    ban=set(cpu(groups).flatten().tolist()+cpu(shared).tolist())
    controls=[]
    for g in cpu(groups):
        arr=[];taken=set(ban)
        for i in g:
            k=next(int(v)for v in np.argsort(abs(cpu(rms)-float(rms[i]))) if v not in taken)
            taken.add(k);arr.append(k)
        controls.append(arr)
    control=gpu(controls)
    np.savez(s.out/'groups.npz',groups=cpu(groups),control=controls,shared=cpu(shared),rms=cpu(rms),scores=cpu(scores),fit=cpu(fit))
    write(s.out/'locked.json',dict(hash=sha(s.out/'groups.npz'),when=time.strftime('%F %T')))
    keep=gpu(sorted(ban|set(sum(controls,[]))))
    zc=raw[0]*raw[1];mo=b.mlp.down_proj(zc)
    err=float((clean[0]*clean[1]-z).abs().max());assert err<.03,err
    np.savez(s.out/'units.npz',ids=cpu(keep),z=cpu(z[:,keep]),clean=cpu(clean[:,:,keep]),cut=cpu(raw[:,:,keep]),error=err)
    def piece(x,g):return x[:,g]@w[:,g].T
    ix=ar(len(rows))
    def own(x,gs=groups):return t.stack([piece(x,g)for g in gs])[task,ix]
    def change(u):return post(orig+u)-post(orig)
    remove=[change(-piece(z,g))for g in groups]
    u=own(z);a=change(-own(z,control));d=change(-u)
    equal=F.normalize(a,dim=-1)*d.norm(dim=-1,keepdim=True)
    assert float(((equal.norm(dim=1)-d.norm(dim=1)).abs()/(1+d.norm(dim=1))).max())<.0001
    out=[last,*[last+r for r in remove],last+a,last+equal]
    for k in ['reform','same','different','alias']:
        donor=ix^1 if k=='reform' else gpu([r[k]for r in rows])
        # Unavailable donor = zero recovery; never score that cell.
        v=t.where((donor>=0)[:,None],u[donor],0)
        out.append(last+change(v-u))
    out.extend([last+change(-piece(z,shared)),cut+post(mo),cut+post(mo+own(z-zc)),cut+post(mo+own(z-zc,control)),(last+d)-d])
    assert len(out)==len(arms)
    a=t.stack(out)
    np.savez(s.out/'dose.npz',norm=cpu((a-last).norm(dim=-1)))
    return a
def output(state,doc):
    head=s.load('lm_head.weight');out=[]
    for j in range(0,len(doc['rows']),32):
        h=s.net.model.norm(state[:,j:j+32])
        ref=h[0]@head.T
        idx=ref.argmax(-1)
        arms1=[]
        for v in h.split(4):
            logits=v@head.T
            vals,top=logits.topk(3);den=logits.logsumexp(-1)
            orig=logits[:,ar(len(idx)),idx]
            arms1.append([cpu(a) for a in (top,vals,den,orig,logits[:,:,[i[0]for i in s.cols]])])
        out.append([np.concatenate(a)for a in zip(*arms1)])
    np.savez(s.out/'output.npz',**dict(zip(['tokens','values','den','orig','logits'],[np.concatenate(a,axis=1)for a in zip(*out)])))
@t.no_grad()
def work(doc):
    rows=read(R/'rows.json');items=doc['rows'];D=doc['model']['blocks'];target=D-4
    x,p=runner.inputs([r['ids']for r in items])
    def mask(k):return gpu([[j in r[k]for j in range(s.W)]for r in items])
    N,A=mask('N'),mask('R');idx=ar(len(p))
    routes=[];audit=[];checks=[];points=[0,4,8,14,20,target,D]
    for j in range(D+1):
        if j in points:
            np.save(s.out/f'h{j}.npy',cpu(t.stack([pool(x,N),x[idx,p]])))
        if j==D:break
        with s.layers(j)as(b,):
            route,kv,extra=process(b,x,p,N,A,j==target,j>target,audit)
            routes.append(route)
            if j==target:
                state=intervene(b,x[idx,p],extra,rows);del extra
            if j>target:
                step(b,kv,state,p)
                checks.append(float((state[0]-x[idx,p]).abs().max()));del kv
        checks.append(float(t.stack(audit).max()));audit.clear()
        assert max(checks)<.03,(j,max(checks))
        s.log('B'+str(j),int(91*(j+1)/D))
    np.save(s.out/'route.npy',np.stack(routes))
    checks.append(float((state[0]-state[-1]).abs().max()))
    del x
    t.cuda.empty_cache()
    output(state,doc)
    arr=np.load(s.out/'output.npz')
    checks.append(float(abs(arr['logits'][0]-arr['logits'][-1]).max()))
    checks.append(float(abs(arr['values'][0,:,0]-arr['orig'][0]).max()))
    write(s.out/'audit.json',dict(points=points,arms=arms,comparisons=checks,peak=max(checks)))
    assert max(checks)<.03,checks
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4786);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4786,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

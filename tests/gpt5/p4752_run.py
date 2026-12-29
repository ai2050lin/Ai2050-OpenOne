"""P4752. Natural fields and held-out last-position MLP interventions."""
from p4747_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,record
from p4726_run import step
from p4667_run import Cache
from p4752_panel import *
import importlib
import torch.nn.functional as F
def pool(x,m):
    return (m.float()[:,None]@x).squeeze(1)/m.sum(1,keepdim=True)
def learn(z,w,rows):
    # Discovery sees only first wording of fit objects and cue family 0.
    fit=gpu([r['split']=='fit'and r['f']==0 for r in rows])
    i=ar(len(z))
    a=z[fit&(i<4096)].reshape(-1,4,z.shape[1])
    b=z[fit&(i>=4096)].reshape(-1,2,2,z.shape[1])
    scale=z[fit].square().mean(0).sqrt()
    norm=w.norm(dim=0)
    strength=norm*scale
    select=(a-a.mean(1,keepdim=True)).mean(0).abs()
    sense=(b[:,:,1]-b[:,:,0]).square().mean((0,1)).sqrt()
    scores=t.cat([select,sense[None]])*norm
    ix=scores.topk(32,dim=1).indices
    rms=cpu(strength);ban=set(cpu(ix).flatten().tolist())
    active=[]
    for group in cpu(ix):
        used=set(ban);ctrl=[]
        for j in group:
            q=next(int(v)for v in np.argsort(abs(rms-rms[j]))if v not in used)
            ctrl.append(q);used.add(q)
        active.append(ctrl)
    np.savez(s.out/'units.npz',scores=cpu(scores),ids=cpu(ix),rms=rms,active=active,fit=cpu(fit))
    write(s.out/'group.json',dict(hash=sha(s.out/'units.npz'),when=time.strftime('%F %T')))
    return ix,gpu(active)
def process(b,x,p,N,A,deep,later,audit):
    layer=b.self_attn;net=importlib.import_module(layer.__module__)
    kvs=[];paths=[];zs=[];mlps=[]
    for start in range(0,len(p),40):
        sl=slice(start,start+40);h=x[sl];end=p[sl];j=ar(len(h));m=N[sl];a=A[sl]
        pre=b.input_layernorm(h[j,end])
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
        paths.append(t.stack([mass,amass,prob[j,:,end],fromN.norm(dim=-1),fromA.norm(dim=-1),
                     head.norm(dim=-1),(head*fromN).sum(-1),(head*fromA).sum(-1)],-1))
    return cpu(t.cat(paths)),tuple(t.cat(x)for x in zip(*kvs)) if later else None,(t.cat(zs),t.cat(mlps))if deep else None
def interventions(b,z,orig,last,rows):
    w=b.mlp.down_proj.weight
    ix,active=learn(z,w,rows)
    which=gpu([min(4,r['task'])if r['task']<5 else 3 for r in rows])
    post=getattr(b,'post_mlp_layernorm',lambda x:x)
    def change(g):
        u=z[:,g]@w[:,g].T
        return post(orig-u)-post(orig)
    dx=t.stack([change(g)for g in ix])
    act=t.stack([change(g)for g in active])[which,ar(len(z))]
    own=dx[which,ar(len(z))]
    equal=F.normalize(act,dim=-1)*own.norm(dim=-1,keepdim=True)
    assert float((equal.norm(dim=-1)-own.norm(dim=-1)).abs().div(1+own.norm(dim=-1)).max())<.0001
    np.savez(s.out/'dose.npz',norms=cpu(dx.norm(dim=-1)),ctrl=cpu(act.norm(dim=-1)),which=cpu(which))
    return t.cat([last[None],last[None]+dx,(last+act)[None],(last+equal)[None],((last+own)-own)[None]])
@t.no_grad()
def work(doc):
    rows=read(R/'rows.json');items=doc['rows'];D=doc['model']['blocks'];target=D-4
    s.cols=doc['cols'];s.init_scores()
    x,p=runner.inputs([r['ids']for r in items])
    def mask(k):return gpu([[j in r[k]for j in range(s.W)]for r in items])
    N,A=mask('N'),mask('R');idx=ar(len(p))
    routes=[];audit=[];checks=[];points=[0,4,8,14,20,target,D]
    for j in range(D+1):
        if j in points:
            np.save(s.out/f'h{j}.npy',cpu(t.stack([pool(x,N),pool(x,A),x[idx,p]])))
        if j==D:break
        deep=j in [target,D-1]
        with s.layers(j)as(b,):
            route,kv,extra=process(b,x,p,N,A,deep,j>target,audit)
            routes.append(route)
            if deep:
                z,orig=extra
                np.save(s.out/f'z{j}.npy',cpu(z))
                if j==target:state=interventions(b,z,orig,x[idx,p],rows)
                del extra,z,orig
            if j>target:
                step(b,kv,state,p)
                checks.append(float((state[0]-x[idx,p]).abs().max()))
                del kv
        diff=float(t.stack(audit).max());audit.clear()
        checks.append(diff)
        assert max(checks)<.01,(j,max(checks))
        s.log('B'+str(j),int(91*(j+1)/D))
    np.save(s.out/'route.npy',np.stack(routes))
    checks.append(float((state[0]-state[-1]).abs().max()))
    del x
    t.cuda.empty_cache()
    record(state,'output')
    arr=np.load(s.out/'output.npz')
    checks.append(float(abs(arr['logits'][0]-arr['logits'][-1]).max()))
    write(s.out/'audit.json',dict(points=points,comparisons=checks,peak=max(checks)))
    assert max(checks)<.01

def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4752);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4752,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

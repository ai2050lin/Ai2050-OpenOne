"""P4754. Conditional routes, frozen intersections and alternate-cue rescue."""
from p4747_run import advance
from p4747_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,record
from p4726_run import step
from p4667_run import Cache
from p4754_predict import *
import importlib
import torch.nn.functional as F
def pool(x,m):
    return (m.float()[:,None]@x).squeeze(1)/m.sum(1,keepdim=True)
def process(b,x,p,N,A,I,g,audit):
    layer=b.self_attn;net=importlib.import_module(layer.__module__)
    paths=[];arms=[]
    for start in range(0,len(p),40):
        sl=slice(start,start+40);h=x[sl];end=p[sl];j=ar(len(h));m=N[sl];a=A[sl]
        startval=h[j,end];pre=b.input_layernorm(startval)
        q=layer.q_proj(pre).view(len(h),-1,1,layer.head_dim)
        q=getattr(layer,'q_norm',lambda v:v)(q)
        q=net.apply_rotary_pos_emb(q,q,*(a1[0,end][:,None] for a1 in s.rot))[0]
        hooks=[];cache=Cache();got=[]
        hooks.append(layer.o_proj.register_forward_pre_hook(lambda mod,i:got.append(i[0][j,end])))
        try:h.copy_(b(h,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
        finally:
            for hook in hooks:hook.remove()
        k,v=cache.full

        expand=lambda u:u.repeat_interleave(layer.num_key_value_groups,dim=1)
        score=t.einsum('bhd,bhwd->bhw',q[:,:,0],expand(k))*layer.scaling
        prob=score.masked_fill((ar(s.W)[None]>end[:,None])[:,None],-t.inf).softmax(-1)
        val=expand(v)
        def contribution(mask):
            u=prob*mask[:,None]
            return u.sum(-1),t.einsum('bhw,bhwd->bhd',u,val)
        mass,fromN=contribution(m);amass,fromA=contribution(a)
        imass,fromI=contribution(I[sl])
        head=t.einsum('bhw,bhwd->bhd',prob,val)
        audit.append((head.flatten(1)-got[0]).abs().max())
        # Signed components sum to the full head energy.
        paths.append(t.stack([mass,amass,prob[j,:,end],fromN.norm(dim=-1),fromA.norm(dim=-1),
                     head.norm(dim=-1),(head*fromN).sum(-1),(head*fromA).sum(-1),imass,fromI.norm(dim=-1)],-1))

        on=t.zeros_like(head);on[:,g['heads']]=1
        alt=t.zeros_like(head);alt[:,g['other']]=1
        post=getattr(b,'post_self_attn_layernorm',lambda v:v)
        mlp=getattr(b,'post_mlp_layernorm',lambda v:v)
        def change(d):
            return post(layer.o_proj((head-d).flatten(1)))
        full=change(0)
        dn=change(on*fromN)-full;da=change(on*fromA)-full
        both=change(on*(fromN+fromA+fromI))-full
        other=F.normalize(change(alt*(fromN+fromA+fromI))-full,dim=-1)*both.norm(dim=-1,keepdim=True)
        z=startval+full+t.stack([t.zeros_like(full),dn,da,change(on*fromI)-full,both,other])
        z=z+mlp(b.mlp(b.post_attention_layernorm(z)))
        audit.append((z[0]-h[j,end]).abs().max())
        arms.append(z)
    return cpu(t.cat(paths)),t.cat(arms,1)
def forward(b,x,p,deep):
    zs=[];orig=[];ks=[];vs=[]
    for start in range(0,len(p),32):
        h=x[start:start+32];j=ar(len(h));r=p[start:start+len(h)]
        ca=Cache();hooks=[]
        if deep:
            hooks=[b.mlp.down_proj.register_forward_pre_hook(lambda m,i:zs.append(i[0][j,r])),
                   b.mlp.register_forward_hook(lambda m,i,o:orig.append(o[j,r]))]
        try:h.copy_(b(h,position_embeddings=s.rot,past_key_values=ca if start<N else None,use_cache=False))
        finally:
            for hook in hooks:hook.remove()
        if start<N:
            k,v=ca.full;ks.append(k);vs.append(v)
    return (t.cat(ks),t.cat(vs)),(t.cat(zs),t.cat(orig)) if deep else None
def interventions(b,g,rows,z,orig,last,rz,ro,state):
    w=b.mlp.down_proj.weight
    task=gpu([r['task']for r in rows[:N]]);ix=ar(N)
    post=getattr(b,'post_mlp_layernorm',lambda x:x)
    groups=gpu([ss+uu for ss,uu in zip(g['S'],g['U'])])
    sel=groups[task]
    def gather(y):return y.gather(1,sel)
    def project(a):
        out=t.empty_like(last)
        for i,grp in enumerate(groups):
            at=task==i
            out[at]=a[at]@w[:,grp].T
        return out
    selfz=gather(z[:N])
    forecast=gpu(predict(s.tag,s.out,g,cpu(selfz[C:])))
    measured=project(selfz)
    def replace(y):
        return last+(post(orig[:N]+(y-measured))-post(orig[:N]))
    arms=[replace(t.zeros_like(measured))]+[replace(project(f)) for f in forecast]+[replace(measured)]
    donors=[]
    for f in range(3):
        j=N+256+f*C+ar(C)
        # role controls: reverse priority, swap term, reverse both
        k=ar(N-C)+C
        donors.append(gather(z[t.cat([j,k^[1,8,9][f]])]))
    def split(y):
        s0=t.cat([y[:,:8],t.zeros_like(y[:,8:])],1)
        return project(s0),project(y-s0)
    a,u=split(selfz);ac,uc=split(donors[2])
    def norm(q):return q.norm(dim=-1,keepdim=True)
    direction=F.normalize(uc,dim=-1)*norm(u)
    size=F.normalize(u,dim=-1)*norm(uc)
    assert float(((norm(direction)-norm(u)).abs()/(1+norm(u))).max())<1.e-4
    assert float(((norm(size)-norm(uc)).abs()/(1+norm(uc))).max())<1.e-4
    arms.extend([replace(project(v)) for v in donors])
    arms.extend([replace(a+direction),replace(a+size),replace(ac+u),replace(a+uc)])
    rr=ro[4];routed=project(gather(rz[4]))
    def fix(q):
        return state[4]+(post(rr+(q-routed))-post(rr))
    arms.extend([fix(measured),fix(project(forecast[3]))])
    arms.extend([replace(a+split(v)[1]) for v in donors[:2]])
    np.savez(s.out/'dose.npz',norm=cpu(t.stack([norm(q)[:,0] for q in [u,uc,direction,size]])),
             cos=cpu(F.cosine_similarity(u,uc)),ids=cpu(sel),own=cpu(selfz),donors=cpu(t.stack(donors)))
    return t.cat([state,t.stack(arms)])
@t.no_grad()
def work(doc):
    rows=read(R/'rows.json');items=doc['rows'];D=doc['model']['blocks'];target=D-4;g=doc['groups']
    s.cols=doc['cols'];s.init_scores()
    x,p=runner.inputs([r['ids']for r in items])
    def mask(k):return gpu([[j in r[k]for j in range(s.W)]for r in items[:N]])
    nm,cu=mask('N'),mask('R');idx=ar(N);ig=mask('I')
    audit=[];checks=[];points=[0,8,14,g['block'],target,D]
    for j in range(D+1):
        if j in points:
            np.save(s.out/f'h{j}.npy',cpu(t.stack([pool(x[:N],nm),pool(x[:N],cu),x[idx,p[:N]],pool(x[:N],ig|(~ig.any(1)[:,None]&cu))])))
        if j==D:break
        with s.layers(j)as(b,):
            if j<g['block']:advance(b,x)
            elif j==g['block']:
                route,state=process(b,x[:N],p[:N],nm,cu,ig,g,audit)
                np.save(s.out/'route.npy',route)
                advance(b,x[N:])
                checks.append(float(t.stack(audit).max()))
            else:
                kv,extra=forward(b,x,p,j==target)
                zs=[];ml=[];hooks=[]
                if j==target:
                    hooks=[b.mlp.down_proj.register_forward_pre_hook(lambda m,i:zs.append(i[0][:,0].reshape(len(state),-1,i[0].shape[-1]))),
                           b.mlp.register_forward_hook(lambda m,i,o:ml.append(o[:,0].reshape(len(state),-1,s.H)))]
                try:step(b,kv,state,p[:N])
                finally:
                    for hook in hooks:hook.remove()
                del kv
                if j==target:
                    rz=t.cat(zs,1);ro=t.cat(ml,1);z,orig=extra
                    np.save(s.out/'routed.npy',cpu(rz));np.save(s.out/'natural.npy',cpu(z))
                    checks.append(float((rz[0]-z[:N]).abs().max()))
                    state=interventions(b,g,rows,z,orig,x[idx,p[:N]],rz,ro,state)
                    del extra,rz,ro,z,orig,zs,ml
            if j>=g['block']:
                checks.append(float((state[0]-x[idx,p[:N]]).abs().max()))
        assert max(checks+[0])<.03,(j,checks)
        s.log('B'+str(j),int(91*(j+1)/D))
    checks.append(float((state[0]-state[12]).abs().max()))
    rest=x[ar(len(p)),p][N:].clone()
    del x
    t.cuda.empty_cache()
    assert len(state)==len(ARMS)
    record(state,'output');record(rest[None],'base')
    arr=np.load(s.out/'output.npz')
    checks.append(float(abs(arr['logits'][0]-arr['logits'][12]).max()))
    write(s.out/'audit.json',dict(points=points,comparisons=checks,peak=max(checks)))
    assert max(checks)<.03

def go(tag):
    check_write(R,14<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4754);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4754,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

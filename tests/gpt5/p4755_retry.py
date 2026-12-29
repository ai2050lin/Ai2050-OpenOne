"""P4755. Parallel paths, full gloss scores and damage-conditioned rescue."""
from p4747_run import advance
from p4747_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,record
from p4726_run import step
from p4667_run import Cache
from p4755_predict import *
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
        alt=t.zeros_like(head);alt[:,g['alt']]=1
        branch=t.zeros_like(head);branch[:,g['other']]=1
        post=getattr(b,'post_self_attn_layernorm',lambda v:v)
        mlp=getattr(b,'post_mlp_layernorm',lambda v:v)
        def change(d):
            return post(layer.o_proj((head-d).flatten(1)))
        full=change(0)
        src=fromN+fromA+fromI
        dn=change(on*src)-full;da=change(branch*src)-full
        both=change((on+branch)*src)-full
        other=F.normalize(change(alt*(fromN+fromA+fromI))-full,dim=-1)*both.norm(dim=-1,keepdim=True)
        z=startval+full+t.stack([t.zeros_like(full),dn,da,both,other])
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

def projected(w,target):
    a=w.double()
    gram=a.T@a
    pen=gram.diag().mean()*.1
    return t.linalg.solve(gram+pen*t.eye(len(gram),device='cuda'),a.T@target.double().T).T.float()
def repair(b,g,rows,z,orig,rz,ro,state,receiver):
    W=b.mlp.down_proj.weight
    big=gpu(g['big']);task=gpu([r['task']for r in rows[:N]])
    small=gpu([ss+uu for ss,uu in zip(g['S'],g['U'])])
    sel=small[task];w=W[:,big]
    post=getattr(b,'post_mlp_layernorm',lambda x:x)
    # Approximate frozen denominator of GLM post norm only in discovery teacher.
    y=state[0]-state[3]
    if hasattr(b,'post_mlp_layernorm'):
        y=y*(ro[3].square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
        basis=w*b.post_mlp_layernorm.weight[:,None]
    else:basis=w
    oracle=projected(basis,y)
    local=t.empty_like(oracle)
    local.zero_()
    mapid=gpu([[g['big'].index(x)for x in ss+uu] for ss,uu in zip(g['S'],g['U'])])
    for i,pick in enumerate(mapid):
        at=t.where(task==i)[0];local[at[:,None],pick]=projected(basis[:,pick],y[at])
    own=rz[0][:,big];bad=rz[3][:,big]
    x14=np.load(s.out/'h14.npy',mmap_mode='r')
    pred=estimate(x14,cpu(receiver),cpu(own),cpu(own-bad),cpu(oracle))
    # Separate projection onto only the original 16 dimensions.
    smPred=t.empty_like(local)
    for a in range(5):
        ids=np.arange(E+a,N,4)if a<4 else np.arange(E)
        parity=ids//32%2 if a==4 else (ids-E)//16%2
        for fold in range(2):
            tr=ids[parity!=fold];te=ids[parity==fold]
            smPred[te]=gpu(forecast([*x14[:,tr],cpu(receiver[tr])],cpu(local[tr]).astype(float),[*x14[:,te],cpu(receiver[te])])).float()
    np.savez(s.out/'prediction.npz',pred=pred,local=cpu(smPred),receiver=cpu(receiver),oracle=cpu(oracle),teacherLocal=cpu(local))
    write(s.out/'locked.json',dict(when=time.strftime('%F %T'),sha=sha(s.out/'prediction.npz')))
    avg,p14,pd,diff,project,shuffle=gpu(pred)
    keep=t.zeros_like(own).scatter_(1,mapid[task],1.)
    def lift(v):return v@w.T
    def put(a,v):return state[a]+(post(ro[a]+lift(v))-post(ro[a]))
    rand=t.randn_like(project)
    rand=rand*(lift(project).norm(dim=-1,keepdim=True)/lift(rand).norm(dim=-1,keepdim=True).clamp_min(1.e-10))
    dx=t.stack([lift(v).norm(dim=-1)for v in [project,rand,shuffle,oracle]])
    assert float(((dx[0]-dx[1]).abs()/(1+dx[0])).max())<1e-4
    np.save(s.out/'energy.npy',cpu(dx))
    out=[put(0,-own*keep),put(3,(avg-bad)*keep),put(3,(p14-bad)*keep),put(3,(pd-bad)*keep),
         put(3,(own-bad)*keep),put(3,diff*keep),put(3,smPred),put(3,project),put(3,shuffle),put(3,rand),put(3,oracle),put(0,own-own)]
    return t.cat([state,t.stack(out)])
class Prefix:
    def __init__(self,kv,idx,p):self.kv=kv;self.idx=idx;self.p=p
    def update(self,k,v,*args,**kwargs):
        return tuple(t.cat([q[self.idx,:,:self.p],r],2)for q,r in zip(self.kv,(k,v)))
def suffix_step(b,kv,u,p):
    # Starting from the intervened last prompt token. All subsequent tokens causal and teacher-forced.
    n,m,len1,h=u.shape
    rot=tuple(q[:,p:p+len1]for q in s.rot)
    mask=(ar(s.W)[None,:p+len1]<=p+ar(len1)[:,None])[None,None]
    ids=gpu(BASE).repeat(2)
    for i in range(0,m,16):
        v=u[:,i:i+16];z=v.reshape(-1,len1,h)
        got=b(z,position_embeddings=rot,attention_mask=mask,past_key_values=Prefix(kv,ids[i:i+16].repeat(n),p),use_cache=False)
        v.copy_(got.reshape_as(v))
def suffix_scores(y,targets,mask,name):
    head=s.load('lm_head.weight')
    n,m,l,h=y.shape
    target=targets[None].expand(n,-1,-1).flatten()
    idx=t.where(mask[None].expand(n,-1,-1).flatten())[0]
    score=t.zeros_like(target,dtype=t.float32);top=t.zeros_like(target)
    flat=y.reshape(-1,h)
    for i in idx.split(128):
        raw=s.net.model.norm(flat[i])@head.T
        score[i]=raw.gather(1,target[i,None])[:,0]-raw.logsumexp(-1)
        top[i]=raw.argmax(-1)
    np.savez(s.out/(name+'.npz'),lp=cpu(score.view(n,m,l)),first=cpu(top.view(n,m,l)),mask=cpu(mask),target=cpu(targets))
@t.no_grad()
def work(doc):
    rows=read(R/'rows.json');items=doc['rows'];D=doc['model']['blocks'];target=D-4;g=doc['groups'];at=g['block']
    s.cols=doc['cols'];s.init_scores()
    x,_=runner.inputs([r['ids']for r in items]);p=gpu([r['end']for r in items])
    q=int(p[0]);width=max(len(r['suffix']) for r in items)
    ids=gpu(np.r_[BASE,BASE+N])
    tm=gpu([r['suffix']+[0]*(width-len(r['suffix']))for r in items])
    valid=ar(width)[None,:]<gpu([len(r['suffix'])for r in items])[:,None]
    assert q+width<=s.W
    def mask(k):return gpu([[j in r[k]for j in range(s.W)]for r in items[:N]])
    nm,cu,ig=mask('N'),mask('R'),mask('I');idx=ar(N);m=cu|ig
    lo=m.int().argmax(-1);hi=s.W-1-m.flip(1).int().argmax(-1)
    audit=[];checks=[];points=sorted(set([0,8,14,18,20,at,target,D]))
    for j in range(D+1):
        if j in points:
            np.save(s.out/f'h{j}.npy',cpu(t.stack([pool(x[:N],nm),x[idx,lo],x[idx,hi],x[idx,p[:N]]])))
        if j==D:break
        with s.layers(j)as(b,):
            if j<at:advance(b,x)
            elif j==at:
                route,state=process(b,x[:N],p[:N],nm,cu,ig,g,audit)
                np.save(s.out/'route.npy',route);advance(b,x[N:])
                checks.append(float(t.stack(audit).max()))
                clamps=t.stack([state[3]]*3)
                u=x[ids,q:q+width][None].expand(len(FULL),-1,-1,-1).clone()
            else:
                kv,extra=forward(b,x,p,j==target)
                view=t.cat([state,clamps]) if j<=target else state
                mapping=[h if h<len(view)else (0 if h==19 else 3)for h in FULL]
                u[:,:,0]=view[mapping][:,gpu(BASE)].repeat(1,2,1)
                del view
                suffix_step(b,kv,u,q)
                if j<=target:
                    if j==target:receiver=state[3].clone()
                    for ix,mode in enumerate(['att','mlp','both']):
                        y=t.stack([state[0],clamps[ix]])
                        if mode=='both':
                            hook=b.self_attn.o_proj.register_forward_hook(lambda mod,i,z:z[:len(z)//2].repeat(2,1,1))
                            try:step(b,kv,y,p[:N],'mlp')
                            finally:hook.remove()
                        else:step(b,kv,y,p[:N],mode)
                        clamps[ix]=y[1]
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
                    checks.append(float((rz[0]-z[:N]).abs().max()))
                    np.save(s.out/'routed.npy',cpu(rz))
                    state=repair(b,g,rows,z,orig,rz,ro,t.cat([state,clamps]),receiver)
                    del extra,rz,ro,z,orig,zs,ml,clamps
            if j>=at:checks.append(float((state[0]-x[idx,p[:N]]).abs().max()))
        assert max(checks+[0])<.03,(j,checks)
        if t.cuda.mem_get_info()[0]<3500*2**20:t.cuda.empty_cache()
        s.log('B'+str(j),int(87*(j+1)/D))
    checks.append(float((state[0]-state[-1]).abs().max()))
    checks.append(float((u[:,:,0]-state[FULL][:,gpu(BASE)].repeat(1,2,1)).abs().max()))
    u[:,:,0]=state[FULL][:,gpu(BASE)].repeat(1,2,1)
    ref=x[ids,q:q+width]
    checks.append(float(((u[0]-ref)*valid[ids,:,None]).abs().max()))
    # Natural rows with known continuations, including it and opposite-target completions.
    del ref
    t.cuda.empty_cache()
    s.log('natural answers',89)
    suffix_scores(x[:,q:q+width][None],tm,valid,'gloss')
    del x
    t.cuda.empty_cache()
    s.log('causal answers',92)
    suffix_scores(u,tm[ids],valid[ids],'continued')
    del u
    t.cuda.empty_cache()
    assert len(state)==len(ARMS)
    s.log('distributions',96)
    record(state,'output')
    arr=np.load(s.out/'output.npz')
    checks.append(float(abs(arr['logits'][0]-arr['logits'][-1]).max()))
    write(s.out/'audit.json',dict(points=points,comparisons=checks,peak=max(checks)))
    assert max(checks)<.03

def go(tag):
    check_write(R,14<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4755);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4755,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            work(doc);t.cuda.empty_cache();s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])


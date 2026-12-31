"""P4757. Frozen discovery families, streamed natural paths and exact suffix replay."""
from p4755_retry import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,record,Cache,Prefix,suffix_scores,advance
from p4757_predict import *
def natural(b,x,q):
    kk=[];vv=[];zz=[]
    for j,h in enumerate(x.split(32)):
        ca=Cache()
        hook=b.mlp.down_proj.register_forward_pre_hook(lambda m,i:zz.append(i[0][:,q:q+2].clone()))
        try:h.copy_(b(h,position_embeddings=s.rot,past_key_values=ca,use_cache=False))
        finally:hook.remove()
        k,v=ca.full;kk.append(k[:,:,:q].contiguous());vv.append(v[:,:,:q].contiguous())
    return (t.cat(kk),t.cat(vv)),t.cat(zz)
def norm(x):return x.norm(dim=-1,keepdim=True)
def choose(b,z,j,readout,x14,recv):
    w=b.mlp.down_proj.weight
    frozen=np.load(prior56/s.tag/f'pred{j}.npz')
    chosen=gpu(frozen['chosen']);ctrl=gpu(frozen['ctrl'])
    dz=(z-z[ar(len(z))^1])/2
    delta=dz[:,1]
    # New group picked by discovery-only scene contrast of real word minus foil, no unembed.
    score=(delta[:TRAIN]-delta[2*N:2*N+TRAIN]).square().mean(0).sqrt()*norm(w.T).flatten()
    score[chosen]=-1;score[ctrl]=-1
    new=score.topk(C).indices
    wb=w[:,chosen];target=delta[:,chosen]
    pa,pr=predict(x14,cpu(recv),cpu(target[:TRAIN]))
    prediction=s.out/f'pred{j}.npz'
    np.savez(prediction,early=pa,receiver=pr,wrong=cross(pr),input=cpu(recv),chosen=cpu(chosen),ctrl=cpu(ctrl),new=cpu(new),rank=cpu(score))
    write(s.out/f'lock{j}.json',dict(sha=sha(prediction),when=time.strftime('%F %T')))
    goal=target@wb.T
    g=goal[:N];prompt=dz[:N,0,chosen]@wb.T
    def match(a,h):return a*norm(h)/norm(a).clamp_min(1.e-12)
    c=match(delta[:N,ctrl]@w[:,ctrl].T,g)
    fresh=match(delta[:N,new]@w[:,new].T,g)
    p=gpu(pr)@wb.T
    rand=match(t.randn_like(gpu(pr))@wb.T,p)
    pred=gpu(pa)@wb.T
    sh=gpu(cross(pr))@wb.T
    err=max(float(((norm(a)-norm(d)).abs()/(1+norm(d))).max())for a,d in [(c,g),(fresh,g),(p,rand)])
    assert err<1.e-4
    stack=t.stack([g,c,pred,p,sh,rand,fresh,prompt]).transpose(0,1)
    np.savez(s.out/f'write{j}.npz',target=cpu(target),W=cpu(wb),gram=cpu(stack@stack.transpose(1,2)),controlError=err)
    zero=t.zeros_like(g)
    edits=t.stack([zero,-g if j==s.stages[0]else zero,-g if j==s.stages[1]else zero,-g,-c,zero,-g,-fresh,
                    pred-g,p-g,-p-g,sh-g,rand-g,-g,.5*p-g,2*p-g])
    return edits,-goal[2*N:],prompt
def step(b,u,kv,q,index,edits=None,prompt=None):
    n,m,l,width=u.shape
    mask=(ar(s.W)[None,:]<=q+ar(l)[:,None])[None,None]
    rot=tuple(o[:,q:q+l]for o in s.rot)
    for j in range(0,m,16 if n>1 else 128):
        v=u[:,j:j+(16 if n>1 else 128)];M=v.shape[1]
        ids=index[j:j+M];z=v.reshape(-1,l,width)
        hooks=[]
        def change(mod,i,o):
            a=o.clone().view(n,M,l,width)
            if edits is not None:a[:,:,1]+=edits[:,ids] if n==1 else edits[:,ids%N]
            if edits is not None and n>1:a[13,:,1]-=edits[3,ids%N]
            if prompt is not None:a[[5,6],:,0]-=prompt[ids%N][None]
            return a.reshape_as(o)
        if edits is not None:hooks.append(b.mlp.down_proj.register_forward_hook(change))
        try:out=b(z,position_embeddings=rot,attention_mask=mask,past_key_values=Prefix(kv,ids.repeat(n),q),use_cache=False)
        finally:
            for h in hooks:h.remove()
        v.copy_(out.view_as(v))
def free3(doc,first):
    # Greedy continuation on natural held prompts, two additional full passes without gold tokens.
    a=[row['ids'][:row['q']+1]+[int(v)]for row,v in zip(doc['rows'][TRAIN:N],first)]
    D=doc['model']['blocks']
    for idx in range(2):
        x,_=runner.inputs(a)
        for j in range(D):
            with s.layers(j)as(b,):advance(b,x)
            if t.cuda.mem_get_info()[0]<3500*2**20:t.cuda.empty_cache()
            if j%10==0:s.log('free'+str(idx+2)+' B'+str(j),78+idx*10+j*10//D)
        t.cuda.empty_cache()
        head=s.load('lm_head.weight')
        nxt=t.cat([(s.net.model.norm(v[:,-1])@head.T).argmax(1)for v in x.split(64)])
        for row,i in zip(a,cpu(nxt)):row.append(int(i))
        del head,x
        t.cuda.empty_cache()
    write(s.out/'free.json',[row[-3:] for row in a])
@t.no_grad()
def work(doc):
    rows=doc['rows'];q=rows[0]['q'];s.stages=doc['layers'];D=doc['model']['blocks']
    ids=gpu([r['suffix']for r in rows])
    x,_=runner.inputs([r['ids']for r in rows])
    assert s.W==q+3
    masks=t.ones_like(ids,dtype=t.bool)
    read=None
    checks=[];points=sorted(set([0,8,14,20,*s.stages,D-1,D]))
    for j in range(D+1):
        if j in points:
            h=t.stack([x[:N,q-7],x[:N,q-6],x[:N,q-2],x[:N,q],x[:N,q+1]])
            np.save(s.out/f'h{j}.npy',cpu(h))
            np.save(s.out/f'roles{j}.npy',cpu(x[:,q+1].reshape(6,N,-1)[::2]))
            if j==14:x14=cpu(h)
            del h
            t.cuda.empty_cache()
            suffix_scores(x[:,q:][None],ids,masks,'lens'+str(j))
            t.cuda.empty_cache()
        if j==D:break
        with s.layers(j)as(b,):
            if j<s.stages[0]:advance(b,x)
            else:
                if j==s.stages[0]:
                    u=x[:2*N,q:][None].expand(len(A),-1,-1,-1).clone()
                    other=x[2*N:,q:][None].clone()
                kv,z=natural(b,x,q)
                if j in s.stages:
                    np.save(s.out/f'z{j}.npy',cpu(z))
                    edits,ctrl,prompt=choose(b,z,j,read,x14,u[3,:N,1])
                    ed=t.zeros((1,len(x),s.H),device='cuda')
                    ed[0,2*N:]=ctrl
                else:ed=edits=prompt=None
                step(b,u,kv,q,ar(2*N),edits,prompt)
                step(b,other,kv,q,ar(4*N)+2*N,ed)
                checks.extend([float(abs(u[0]-x[:2*N,q:]).max()),float(abs(u[0]-u[13]).max()),
                               float(abs(u[:,:N,:2]-u[:,N:,:2]).max())])
                assert max(checks)<.03,(j,max(checks))
                del kv,z,ed,edits
        if t.cuda.mem_get_info()[0]<3500*2**20:t.cuda.empty_cache()
        s.log('B'+str(j),int(70*(j+1)/D))
    del x
    t.cuda.empty_cache()
    suffix_scores(other,ids[2*N:],masks[2*N:],'foil')
    del other
    t.cuda.empty_cache()
    s.log('suffix',72)
    sel=t.cat([ar(TRAIN),ar(TRAIN)+N])
    suffix_scores(u[:,sel],ids[sel],masks[sel],'discovery')
    forecast_file=s.out/'forecast.npz'
    jointpred,choices,baseline=joint(x14,np.load(s.out/'discovery.npz')['lp'])
    np.savez(forecast_file,pred=jointpred,pick=choices,mean=baseline)
    write(s.out/'forecast.json',dict(sha=sha(forecast_file),when=time.strftime('%F %T')))
    eos=s.net.config.eos_token_id
    stop=doc['end']+(eos if isinstance(eos,list)else [eos])
    head=s.load('lm_head.weight')[stop].clone()
    np.savez(s.out/'stop.npz',cols=stop,logits=cpu(s.net.model.norm(u[:,:,2])@head.T))
    del head
    suffix_scores(u,ids[:2*N],masks[:2*N],'effects')
    state=u[:,:N,1].contiguous();del u
    t.cuda.empty_cache()
    record(state,'output')
    del state
    t.cuda.empty_cache()
    raw=np.load(s.out/f'lens{D}.npz')
    eff=np.load(s.out/'effects.npz')
    checks.append(float(abs(raw['lp'][0,:2*N]-eff['lp'][0]).max()))
    assert max(checks)<.03
    s.log('greedy',77)
    free3(doc,raw['first'][0,TRAIN:N,0])
    write(s.out/'audit.json',dict(points=points,checks=checks,peak=max(checks)))
def go(tag):
    check_write(R,14<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4757);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4757,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

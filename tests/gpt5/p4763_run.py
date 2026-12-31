"""Target-specific last-query runs, natural prefix intact."""
from p4762_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,step,last
from p4763_panel import *
def local(b,x,sl,p,j,doc,box):
    sel=doc['target'].get(str(j),[]);pair=doc['ctrl'].get(str(j),[])
    hook=[];iy=ar(len(sl));head=doc['model']['blocks']-9
    def embed(m,i):
        if sel:box.setdefault(j,[]).append(cpu(i[0][iy,p][:,sel]))
    def att(m,i):
        box.setdefault('head',[]).append(cpu(i[0][iy,p]))
    if sel:hook.append(b.mlp.down_proj.register_forward_pre_hook(embed))
    if j==head and s.tag!='qwen':hook.append(b.self_attn.o_proj.register_forward_pre_hook(att))
    try:return step(b,x,s.rot,s.W)
    finally:
        for h in hook:h.remove()
def selection(doc,box):
    tag=s.tag;D=doc['model']['blocks'];n=doc['model']['heads']
    stats={};fit=np.array([i for i,r in enumerate(read(R/'rows.json')) if r['split']=='fit'])
    for j,b in box.items():box[j]=np.concatenate(b)
    for j in doc['target']:
        stats[j]=box[int(j)][fit].mean(0).tolist()
    if tag=='qwen':
        spec=dict(selected={29:14,32:9},control={29:15,32:10})
    else:
        z=np.concatenate([box[int(j)][fit] for j in doc['target']],1).astype(float)
        x=box['head'][fit].reshape(len(fit),n,-1).astype(float)
        power=np.sqrt((x*x).mean((0,2)))
        z=(z-z.mean(0))/(z.std(0)+1e-7);x=x-x.mean(0)
        score=np.array([np.linalg.norm(u.T@z)/max(1e-9,np.linalg.norm(u)) for u in x.transpose(1,0,2)])
        a=int(score.argmax());dist=abs(power-power[a]);dist[a]=np.inf
        spec=dict(selected={D-9:a},control={D-9:int(dist.argmin())},trainRMS=power.tolist(),trainAssociation=score.tolist())
    write(s.out/'freeze.json',dict(**spec,zFit=stats,fit=fit.tolist(),time=time.strftime('%F %T')))
    return spec
def inject(b,j,doc,box,spec,y,kv,p,idx):
    A=doc['arms'];C=len(A);n=len(p);tag=s.tag
    def ix(x):return A.index(x)
    def pick(keys):return [ix(x) for x in keys]
    def edit(m,i):
        v=i[0].view(C,n,-1,b.self_attn.head_dim).clone()
        keys=['both','restore','gate','up','alt','heads',f'h{j}']if tag=='qwen'else ['attn','restore','gate','up','alt']
        ctrl=['bothCtrl','headsCtrl']if tag=='qwen'else['attnCtrl']
        v[pick(keys),:,spec['selected'][j]]=0
        v[pick(ctrl),:,spec['control'][j]]=0
        return (v.view_as(i[0]),)
    def drop(m,i,o):
        v=o.view(C,n,-1).clone()
        keys=['mlpsCtrl','bothCtrl']if j in (29,30)else['mlps',f'm{j}','both','restore','alt','gate','up']
        v[pick(keys)]=0
        return v.view_as(o)
    sel=doc['target'].get(str(j),[]);ctrl=doc['ctrl'].get(str(j),[])
    store={};h=[]
    def g(m,i,o):
        v=o.reshape(C,n,-1);store['gate']=v[:,:,sel].clone()
        if tag=='glm':store['up']=v[:,:,gpu(sel)+v.shape[2]//2].clone()
    def u(m,i,o):store['up']=o.view(C,n,-1)[:,:,sel].clone()
    def z(m,i):
        v=i[0].view(C,n,-1);out=v.clone();store['z']=v[:,:,sel].clone()
        out[ix('off'),:,sel]=0;out[ix('ctrl'),:,ctrl]=0
        out[ix('allOff')]=0
        for a,l in [('retain',sel),('retainCtrl',ctrl)]:
            out[ix(a)]=0;out[ix(a)][:,l]=v[ix(a)][:,l]
        out[ix('restore')][:,sel]=v[0][:,sel];out[ix('alt')][:,ctrl]=v[0][:,ctrl]
        for k in ['gate','up']:
            out[ix(k)][:,sel]=t.nn.functional.silu(store['gate'][0 if k=='gate'else ix(k)])*store['up'][0 if k=='up' else ix(k)]
        out[ix('mean')][:,sel]=gpu(box['means'][j])
        out[ix('shuffled')][:,sel]=gpu(box[j][box['perm'][idx]])
        if tag=='qwen':
            for a,label in enumerate(sel):out[ix(f'u{a}'),:,label]=0
        else:
            branch='early'if j<(37 if tag=='glm'else 31)else'late'
            out[ix(branch),:,sel]=0
        store['applied']=out[:,:,sel].clone()
        return (out.view_as(i[0]),)
    if j in spec['selected']:h.append(b.self_attn.o_proj.register_forward_pre_hook(edit))
    if tag=='qwen'and j in (29,30,31,32):h.append(b.mlp.register_forward_hook(drop))
    if sel:
        if tag=='glm':h.append(b.mlp.gate_up_proj.register_forward_hook(g))
        else:h.extend([b.mlp.gate_proj.register_forward_hook(g),b.mlp.up_proj.register_forward_hook(u)])
        h.append(b.mlp.down_proj.register_forward_pre_hook(z))
    try:
        rows=ar(n).repeat(C)
        ans=last(b,y.reshape(C*n,s.H),tuple(a[rows]for a in kv),p[rows]).reshape(C,n,-1)
    finally:
        for handle in h:handle.remove()
    return ans,store
def score(y,doc,natural):
    w=s.load('lm_head.weight');refs=gpu(doc['ref']);logs=collections.defaultdict(list)
    for ix in ar(N).split(10):
        logits=s.net.model.norm(y[:,ix].transpose(0,1))@w.T
        sc,tok=logits.topk(5);lp=logits.log_softmax(-1);prob=lp.exp()
        def get(x):return lp.gather(2,x[:,None,None].expand(-1,len(doc['arms']),1)).squeeze(-1)
        for k,v in dict(ids=tok,logits=sc,lp=get(tok[:,0,0]),ref=get(refs[ix].clamp_min(0)),
            alt=get(tok[:,0,1]),entropy=-(lp*prob).sum(-1),kl=((lp[:,:1]-lp)*prob[:,:1]).sum(-1)).items():logs[k].append(cpu(v))
    data={k:np.concatenate(v)for k,v in logs.items()}
    data['ref'][np.array(doc['ref'])<0]=np.nan
    assert np.array_equal(data['ids'][:,0],data['ids'][:,1]) and np.max(abs(data['lp'][:,0]-data['lp'][:,1]))<1e-4
    np.savez(s.out/'scores.npz',**data)
    return data
@t.no_grad()
def work(doc):
    tag=s.tag;D=doc['model']['blocks'];start=29 if tag=='qwen'else D-9
    x,p=runner.inputs(doc['seq']);i=ar(N);bank={};h={};box={}
    for j in range(D):
        if j in (0,8,14):

            avg=t.cat([(a*(ar(s.W)[None,:,None]<=pos[:,None,None])).sum(1)/(pos[:,None]+1)for a,pos in zip(x.split(64),p.split(64))])
            np.savez(s.out/f'hs{j}.npz',tip=cpu(x[i,p]),avg=cpu(avg))
        if j>=start:h[j]=x[i,p].clone()
        with s.layers(j)as(b,):
            if j>=start:
                z=[local(b,x[lo:lo+48],i[lo:lo+48],p[lo:lo+48],j,doc,box) for lo in range(0,N,48)]
                bank[j]=tuple(t.cat([a.cpu()for a in q])for q in zip(*z))
                del z
            else:step(b,x,s.rot)
        s.log(f'full B{j}',int(46*(j+1)/D))
    h[D]=x[i,p].clone();del x
    w=s.load('lm_head.weight')
    vals,ids=zip(*[(s.net.model.norm(c)@w.T).topk(5)for c in h[D].split(48)])
    vals=cpu(t.cat(vals));ids=cpu(t.cat(ids));del w
    np.savez(s.out/'natural.npz',ids=ids,logits=vals)
    spec=selection(doc,box);box['means']={int(j):np.array(v,dtype=np.float32)for j,v in read(s.out/'freeze.json')['zFit'].items()}
    rr=read(R/'rows.json');perm=np.arange(N)
    for tag0 in tasks:
        for split in ('fit','hold'):
            ii=[n for n,r in enumerate(rr)if r['task']==tag0 and r['split']==split]
            perm[ii]=np.roll(ii,1)
    box['perm']=perm;np.save(s.out/'donor.npy',perm)
    s.log('locked',48)
    y=h[start][None].repeat(len(doc['arms']),1,1);errors=[]
    for j in range(start,D):
        log=collections.defaultdict(list)
        with s.layers(j)as(b,):
            kv=tuple(v.cuda()for v in bank.pop(j))
            for ix in i.split(16):
                y[:,ix],z=inject(b,j,doc,box,spec,y[:,ix],tuple(v[ix]for v in kv),p[ix],cpu(ix))
                for k,v in z.items():log[k].append(cpu(v))
            del kv
        err=float((y[0]-h[j+1]).abs().max());errors.append(err);assert err<.25,(j,err)
        if log:
            out={k:np.concatenate(v,axis=1)for k,v in log.items()}
            assert np.allclose(out['z'],cpu(t.nn.functional.silu(gpu(out['gate']))*gpu(out['up'])),atol=1e-4,rtol=1e-4)
            np.savez(s.out/f'B{j}.npz',**out)
        s.log('blocked B'+str(j),48+int(43*(j-start+1)/(D-start)))
    data=score(y,doc,ids)
    changed=np.flatnonzero(ids[:,0]!=data['ids'][:,0,0]);err=float(abs(vals[:,0]-data['logits'][:,0,0]).max())
    write(s.out/'audit.json',dict(peak=errors,topChanges=changed.tolist(),logitErr=err))
    assert len(changed)<.01*N and err<.05

def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4763);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4763,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

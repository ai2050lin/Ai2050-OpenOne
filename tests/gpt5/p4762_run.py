"""Native neuron atlas. Exact last-query reverse pass, last-query interventions with causal prefix held intact."""
from p4759_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,Cache,step
from p4762_community import *
class Last:
    def __init__(self,kv,pos):self.kv=kv;self.pos=pos
    def update(self,k,v,*args,**kw):
        return tuple(a.scatter(2,self.pos[:,None,None,None].expand_as(x),x)for a,x in zip(self.kv,(k,v)))
def last(b,y,kv,p):
    return b(y[:,None],position_embeddings=tuple(v[0,p,None,:] for v in s.rot),
       past_key_values=Last(kv,p),attention_mask=(ar(s.W)[None,:]<=p[:,None])[:,None,None],use_cache=False)[:,0]
def nat_head(x):
    w=s.load('lm_head.weight');grad=[];top=[];vals=[]
    for c in x.split(64):
        with t.enable_grad():
            v=c.detach().requires_grad_(True);h=s.net.model.norm(v)@w.T
            a,i=h.topk(8);lp=a[:,0]-h.logsumexp(-1)
            grad.append(t.autograd.grad(lp.sum(),v)[0]);top.append(cpu(i));vals.append(cpu(a.detach()))
    return t.cat(grad),np.concatenate(top),np.concatenate(vals)
def backward(start,D,h,bank,p,grad,anchor):
    scores=t.zeros(T,16,device='cuda');units=t.zeros_like(scores,dtype=t.long);magn={}
    for j in reversed(range(D-7,D)):
        got=[];saved=[];buf=[];err=0.
        with s.layers(j)as(b,):
            kv=tuple(a[:T].cuda()for a in bank[j]);width=b.mlp.down_proj.weight.shape[1]
            for sl in ar(T).split(64):
                with t.enable_grad():
                    q=h[j][sl].detach().requires_grad_(True)
                    z=[]
                    hook=b.mlp.down_proj.register_forward_pre_hook(lambda m,i:z.append(i[0]))
                    try:y=last(b,q,tuple(v[sl]for v in kv),p[sl])
                    finally:hook.remove()
                    gx,gz=t.autograd.grad(y,[q,z[0]],grad[sl])
                err=max(err,float((y.detach()-h[j+1][sl]).abs().max()))
                got.append(gx);a=z[0].detach()[:,0];buf.append(a.square().sum(0))
                a=a*gz[:,0]
                idx=a.abs().topk(16).indices
                v=t.cat([scores[sl],a.gather(1,idx)],1);uid=t.cat([units[sl],idx+j*width],1)
                win=v.abs().topk(16).indices
                scores[sl]=v.gather(1,win);units[sl]=uid.gather(1,win)
            assert err<.05,(j,err)
            magn[j]=cpu((t.stack(buf).sum(0)/T).sqrt()*b.mlp.down_proj.weight.norm(dim=0))
            grad=t.cat(got)
            del kv
        s.log(f'discovery reverse B{j} err={err:.5g}',39+3*(D-j))
    a,v=cpu(units),cpu(scores)
    np.savez(s.out/'attribution.npz',unit=a,score=v,width=width,**{'m'+str(j):x for j,x in magn.items()})
    graph=discover(a,v,magn,D,width,anchor)
    write(s.out/'communities.json',graph)
    write(s.out/'freeze.json',dict(graph=sha(s.out/'communities.json'),rank=sha(s.out/'attribution.npz'),time=time.strftime('%F %T')))
    return graph
def intervene(b,j,D,y,kv,p,anchor,graph):
    ref=A.index;C=len(A);ridx=ar(C)
    head=anchor['route'];hd=b.self_attn.head_dim
    tri=anchor['trio'];c3=graph['triCtrl'];g=graph['group'].get(str(j),[]);ctrl=graph['ctrl'].get(str(j),[])
    store={};handles=[];n=len(p)
    def ohook(m,i):
        a=i[0].reshape(C,n,-1,hd).clone()
        for key,labs in [('selected',['routeOff','routeTrio','routeAlt','routeGroup','routeOther']),('control',['routeCtrl'])]:
            a[[ref(t)for t in labs],:,head[key]]=0
        return (a.view_as(i[0]),)
    def ghook(m,i,o):
        store['gate']=o.view(C,n,-1)[:,: ,tri].clone()
        if s.tag=='glm':store['up']=o.view(C,n,-1)[:,:,gpu(tri)+o.shape[-1]//2].clone()
    def uhook(m,i,o):store.update(up=o.view(C,n,-1)[:,:,tri].clone())
    def change(m,i):
        z=i[0].reshape(C,n,-1);v=z.clone()
        def fix(off,rep,ids):
            v[ref(off)][:,ids]=0
            if rep:v[ref(rep)][:,ids]=z[0][:,ids]
        if j==D-6:
            store['z']=z[:,:,tri].clone()
            fix('trioOff','routeTrio',tri);fix('trioCtrl','routeAlt',c3)
            v[ref('soloOff'),:,tri[0]]=0
        if j==D-4:fix('attrOff',None,anchor['shared'])
        if str(j)in anchor['poly']:fix('polyOff',None,anchor['poly'][str(j)])
        if g:
            store['community']=z[:,:,g].clone()
            fix('groupOff','routeGroup',g);fix('groupCtrl','routeOther',ctrl)
            for a,idx in [('groupOnly',g),('ctrlOnly',ctrl),('layerOff',[])]:
                v[ref(a)].zero_()
                if idx:v[ref(a)][:,idx]=z[ref(a)][:,idx]
        selected=sorted(set(g+(tri if j==D-6 else [])+(anchor['shared'] if j==D-4 else [])+anchor['poly'].get(str(j),[])))
        if selected:
            store['members']=z[[0,ref('routeOff'),ref('routeCtrl')]][:,:,selected].clone()
        return (v.view_as(i[0]),)
    if j==D-12:handles.append(b.self_attn.o_proj.register_forward_pre_hook(ohook))
    if j==D-6:
        if s.tag=='glm':handles.append(b.mlp.gate_up_proj.register_forward_hook(ghook))
        else:handles.extend([b.mlp.gate_proj.register_forward_hook(ghook),b.mlp.up_proj.register_forward_hook(uhook)])
    handles.append(b.mlp.down_proj.register_forward_pre_hook(change))
    try:
        ix=ar(n).repeat(C)
        out=last(b,y.reshape(C*n,s.H),tuple(v[ix]for v in kv),p[ix]).reshape(C,n,s.H)
    finally:
        for h in handles:h.remove()
    return out,store
def results(y,nat,doc):
    w=s.load('lm_head.weight')
    ids=gpu(nat[:,0]);rr=read(R/'rows.json')
    ref=gpu([r.get('nextToken',{}).get(s.tag,-1)for r in rr])
    obs=[]
    for ix in ar(N).split(12):
        r=y[:,ix].transpose(0,1)
        logits=s.net.model.norm(r)@w.T;vals,tok=logits.topk(5)
        lp=logits.log_softmax(-1)
        kl=((lp[:,:1]-lp)*lp[:,:1].exp()).sum(-1)
        def get(tids):return lp.gather(2,tids[ix,None,None].expand(-1,len(A),1)).squeeze(-1)
        obs.append([cpu(z)for z in (tok,vals,kl,get(ids),get(ref.clamp_min(0)))])
    data={k:np.concatenate(v)for k,v in zip(['ids','logits','kl','lp','refLP'],zip(*obs))}
    data['refLP'][M:]=np.nan
    data['target']=cpu(ids);data['reference']=cpu(ref)
    assert np.isfinite(data['lp']).all()
    assert (data['ids'][:,0]==data['ids'][:,1]).all()
    np.savez(s.out/'scores.npz',**data)
    return data
@t.no_grad()
def work(doc):
    D=doc['model']['blocks'];anchor=doc['anchor'];start=D-12
    x,p=runner.inputs(doc['seq']);i=ar(N);bank={};h={}
    for j in range(D):
        if j in (0,8,14):np.save(s.out/f'hs{j}.npy',cpu(x[i,p]))
        if j>=start:h[j]=x[i,p].clone()
        with s.layers(j)as(b,):
            if j>=start:bank[j]=tuple(v.cpu()for v in step(b,x,s.rot,s.W))
            else:step(b,x,s.rot)
        s.log(f'natural B{j}',int(36*(j+1)/D))
    h[D]=x[i,p].clone();del x
    grad,ids,vals=nat_head(h[D])
    np.savez(s.out/'natural.npz',ids=ids,logits=vals)
    t.cuda.empty_cache()
    graph=backward(start,D,h,bank,p,grad,anchor)
    y=h[start][None].repeat(len(A),1,1);checks=[]
    for j in range(start,D):
        logs=collections.defaultdict(list)
        with s.layers(j)as(b,):
            kv=tuple(v.cuda()for v in bank.pop(j))
            for ix in i.split(24):
                y[:,ix],z=intervene(b,j,D,y[:,ix],tuple(v[ix]for v in kv),p[ix],anchor,graph)
                for key,val in z.items():logs[key].append(cpu(val))
            del kv
        err=float((y[0]-h[j+1]).abs().max())
        checks.append(err);assert err<.25,(j,err)
        if logs:
            joined={k:np.concatenate(z,axis=1)for k,z in logs.items()}
            if j==D-6:
                a=gpu(joined['gate']);b0=gpu(joined['up'])
                assert t.allclose(t.nn.functional.silu(a)*b0,gpu(joined['z']),atol=.0001,rtol=.0001)
            np.savez(s.out/f'B{j}.npz',**joined)
        s.log('native block B'+str(j),60+int(33*(j-start+1)/12))
    t.cuda.empty_cache()
    data=results(y,ids,doc)
    changed=(data['ids'][:,0,0]!=ids[:,0])
    err=float(abs(data['logits'][:,0,0]-vals[:,0]).max())
    write(s.out/'audit.json',dict(peak=checks,topChanges=np.where(changed)[0].tolist(),logitErr=err))
    assert changed.sum()<N*.01 and err<.05,(changed.sum(),err)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4762);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4762,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

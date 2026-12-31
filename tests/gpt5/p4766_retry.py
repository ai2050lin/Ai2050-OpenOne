"""P4766. Freeze behavior pairs on full natural runs before fixed native interventions."""
from p4762_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,step,last
from p4766_qg import *
from p4765_trace import Projection
N=None
def inject(b,j,doc,box,spec,y,kv,p,idx):
    A=doc['arms'];C=len(A);n=len(p);tag=s.tag
    def ix(x):return A.index(x)
    def pick(keys):return [ix(x) for x in keys]
    def edit(m,i):
        v=i[0].view(C,n,-1,b.self_attn.head_dim).clone()
        keys=['both','restore','gate','up','alt','heads','ctrlUp','headUp']if tag=='qwen'else ['attn','restore','gate','up','alt']
        ctrl=['bothCtrl','headsCtrl']if tag=='qwen'else['attnCtrl']
        chosen=spec['selected'][j];peer=spec['control'][j];hd=v.shape[-1]
        def size(head):
            return (v[ix('clean'),:,head]@m.weight[:,head*hd:(head+1)*hd].T).norm(dim=1)
        want=size(chosen);before=v[ix("matched"),:,peer].clone();ref=(before@m.weight[:,peer*hd:(peer+1)*hd].T).norm(dim=1);scale=want/ref.clamp_min(1e-12)
        v[ix('matched'),:,peer]*=(1-scale[:,None])
        actual=((before-v[ix('matched'),:,peer])@m.weight[:,peer*hd:(peer+1)*hd].T).norm(dim=1)
        store['energy']=t.stack((want,ref,scale,actual),dim=0)
        v[pick(keys),:,spec['selected'][j]]=0
        v[pick(ctrl),:,spec['control'][j]]=0
        return (v.view_as(i[0]),)
    def drop(m,i,o):
        v=o.view(C,n,-1).clone()
        keys=['mlpsCtrl','bothCtrl']if j in (29,30)else['mlps','both','restore','alt','gate','up','ctrlUp','mlpUp']
        v[pick(keys)]=0
        return v.view_as(o)
    sel=doc['target'].get(str(j),[]);ctrl=doc['ctrl'].get(str(j),[])
    store={};h=[]
    def g(m,i,o):
        v=o.reshape(C,n,-1);store['gate']=v[:,:,sel].clone()
        if tag=='qwen':store['ctrlGate']=v[:,:,ctrl].clone()
        if tag=='glm':store['up']=v[:,:,gpu(sel)+v.shape[2]//2].clone()
    def u(m,i,o):store['up']=o.view(C,n,-1)[:,:,sel].clone();store['ctrlUp']=o.view(C,n,-1)[:,:,ctrl].clone()
    def z(m,i):
        v=i[0].view(C,n,-1);out=v.clone();store['z']=v[:,:,sel].clone()
        out[ix('off'),:,sel]=0;out[ix('ctrl'),:,ctrl]=0
        if tag=='qwen':
            out[ix('restore')][:,sel]=v[0][:,sel];out[ix('alt')][:,ctrl]=v[0][:,ctrl]
            for k in ['gate','up','headUp','mlpUp']:
                out[ix(k)][:,sel]=t.nn.functional.silu(store['gate'][0 if k=='gate' else ix(k)])*store['up'][ix(k) if k=='gate' else 0]
            out[ix('ctrlUp')][:,ctrl]=t.nn.functional.silu(store['ctrlGate'][ix('ctrlUp')])*store['ctrlUp'][0]
            store['ctrlApplied']=out[:,:,ctrl].clone()
            for a,label in enumerate(sel):out[ix(f'u{a}'),:,label]=0
        else:
            branch='early'if j<(37 if tag=='glm'else 31)else'late'
            out[ix(branch),:,sel]=0
        store['applied']=out[:,:,sel].clone()
        return (out.view_as(i[0]),)
    if tag=='qwen'and j in spec['selected']:h.append(b.self_attn.o_proj.register_forward_pre_hook(edit))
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
    w=s.load('lm_head.weight');refs=gpu(doc['ref']);lit=gpu(doc['literal']);logs=collections.defaultdict(list)
    for ix in ar(N).split(10):
        logits=s.net.model.norm(y[:,ix].transpose(0,1))@w.T
        sc,tok=logits.topk(5);lp=logits.log_softmax(-1);prob=lp.exp()
        def get(x):return lp.gather(2,x[:,None,None].expand(-1,len(doc['arms']),1)).squeeze(-1)
        for k,v in dict(ids=tok,logits=sc,rank=(lp>get(refs[ix])[:,:,None]).sum(-1)+1,lp=get(tok[:,0,0]),ref=get(refs[ix].clamp_min(0)),
            literal=get(lit[ix].clamp_min(0)),alt=get(tok[:,0,1]),runnerRank=(lp>get(tok[:,0,1])[:,:,None]).sum(-1)+1,entropy=-(lp*prob).sum(-1),kl=((lp[:,:1]-lp)*prob[:,:1]).sum(-1)).items():logs[k].append(cpu(v))
    data={k:np.concatenate(v)for k,v in logs.items()}
    data['ref'][np.array(doc['ref'])<0]=np.nan
    data['literal'][np.array(doc['literal'])<0]=np.nan
    assert np.array_equal(data['ids'][:,0],data['ids'][:,1]) and np.max(abs(data['lp'][:,0]-data['lp'][:,1]))<1e-4
    np.savez(s.out/'scores.npz',**data)
    return data
@t.no_grad()
def work(doc):
    tag=s.tag;D=doc['model']['blocks'];start=29 if tag=='qwen'else min(map(int,doc['target']))
    x,p=runner.inputs(doc['seq']);i=ar(N);bank={};h={};box={}
    proj=Projection(doc,p) if tag=='qwen'else None
    for j in range(D):
        if j>=start:h[j]=x[i,p].clone()
        with s.layers(j)as(b,):
            if j>=start:
                tmp={};hooks=proj.record(j,b,x,tmp) if proj and j<=34 else []
                try:bank[j]=tuple(v.cpu()for v in step(b,x,s.rot,s.W))
                finally:
                    for hook in hooks:hook.remove()
                if hooks:proj.finish(j,tmp)
            else:step(b,x,s.rot)
        s.log(f'full B{j}',int(46*(j+1)/D))
    h[D]=x[i,p].clone();del x
    w=s.load('lm_head.weight')
    v=[];u=[];pr=[]
    for batch in h[D].split(48):
        lg=s.net.model.norm(batch)@w.T
        val,idx=lg.topk(5);v.append(cpu(val));u.append(cpu(idx))
        pr.append(cpu((val[:,0]-lg.logsumexp(-1)).exp()))
    vals=np.concatenate(v);ids=np.concatenate(u);prob=np.concatenate(pr)
    del w,lg
    np.savez(s.out/'natural.npz',ids=ids,logits=vals,prob=prob)
    rr=read(R/f'{tag}_rows.json');locked=match(rr,doc,ids[:,0],prob)
    spec={key:{int(j):v for j,v in doc[key].items()}for key in ['selected','control']}
    write(s.out/'freeze.json',dict(**locked,sha=sha(s.out/'natural.npz'),time=time.strftime('%F %T')))
    s.log('pairs '+str({k:len(v)for k,v in locked['pairs'].items()}),48)
    y=h[start][None].repeat(len(doc['arms']),1,1);errors=[]
    for j in range(start,D):
        log=collections.defaultdict(list)
        with s.layers(j)as(b,):
            kv=tuple(v.cuda()for v in bank.pop(j))
            for ix in i.split(20 if tag=="qwen"else 48):
                y[:,ix],z=inject(b,j,doc,box,spec,y[:,ix],tuple(v[ix]for v in kv),p[ix],cpu(ix))
                for k,v in z.items():log[k].append(cpu(v))
            del kv
        err=float((y[0]-h[j+1]).abs().max());errors.append(err);assert err<.25,(j,err)
        if log:
            out={k:np.concatenate(v,axis=1)for k,v in log.items()}
            if 'energy'in out:assert np.allclose(out['energy'][0],out['energy'][3],atol=1e-4,rtol=1e-4)
            if 'z'in out:assert np.allclose(out['z'],cpu(t.nn.functional.silu(gpu(out['gate']))*gpu(out['up'])),atol=1e-4,rtol=1e-4)
            np.savez(s.out/f'B{j}.npz',**out)
        s.log('blocked B'+str(j),48+int(43*(j-start+1)/(D-start)))
    np.save(s.out/'tmp-final.npy',cpu(y))
    data=score(y,doc,ids)
    changed=np.flatnonzero(ids[:,0]!=data['ids'][:,0,0]);err=float(abs(vals[:,0]-data['logits'][:,0,0]).max())
    write(s.out/'audit.json',dict(peak=errors,topChanges=changed.tolist(),logitErr=err))
    assert len(changed)<.01*N and err<.05
    if tag=='qwen':
        v=dict(np.load(s.out/'sources.npz'))
        up=np.load(s.out/'B34.npz')['up'][0]
        got=sum(x for a,x in v.items() if a.endswith(('mlp','attention','entry')))*v['B34_scale']
        assert abs(got-up).max()<.003,abs(got-up).max()
    (s.out/'tmp-final.npy').unlink()

def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    assert sha(Path(__file__))==read(R/'revision.json')['sha']
    global N
    N=len(read(R/f'{tag}_rows.json'))
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4766);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4766,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

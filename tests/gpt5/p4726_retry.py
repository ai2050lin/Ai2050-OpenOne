"""P4726: shared physical perturbations, prefix cache cross and suffix response ablations."""
from p4725_run import s,t,runner,paths,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,norm,unit24,cos24,early
from p4667_run import Cache
from p4726_predict import *
def inject(b,h,a,z,clean,n,audit):
    G,U,_=paths(b,h+a,n)
    zv=z.view(n,2,2,2,-1)
    d=((zv[:,0]-zv[:,1])*.5)@b.mlp.down_proj.weight.T
    audit['split']=float(norm(G+U-d).max()/norm(d).max())
    assert audit['split']<.0002
    mid=clean.view(n,2,2,2,-1)-t.stack([d,-d],1)
    expand=lambda v:v[:,None,None,None,:].expand(-1,2,2,2,-1).repeat_interleave(2,0)
    e=unit24(d);f=unit24(G-e*(G*e).sum(-1,keepdim=True))
    length=norm(d[::2,0,1])
    vec=[expand(v[::2,0,q]*length)for q in [1,0]for v in [e,f]]
    vec.append(expand(unit24(t.randn_like(length.expand(-1,s.H)))*length))
    audit['orth']=max(float(cos24(vec[i],vec[i+1]).abs().max())for i in (0,2))
    audit['amp']=max(float(((norm(v)-expand(length)).abs()/expand(length)).max())for v in vec)
    assert audit['orth']<.001 and audit['amp']<1e-5
    np.savez(s.out/'source.npz',d=cpu(d[::2,0]),G=cpu(G[::2,0]),length=cpu(length),random=cpu(vec[-1][::2,0,0,0]))
    own=t.stack([d,-d],1)
    out=[mid]
    for v in vec+[own]:out.extend([mid+v,mid-v])
    out.append(clean.view_as(mid))
    return t.stack(out).flatten(1,4)
def read_stage(v):
    # fixed 17 heads, with and without the change of final RMS scale
    shape=v.shape
    x=v.reshape(-1,s.H)
    var=(x*x).mean(-1,keepdim=True)
    eps=s.net.config.rms_norm_eps
    scale=(var+eps).sqrt().view(*shape[:-1],1)
    score=last_score(v)
    return np.stack([cpu(score),cpu(score*(scale/scale[:1]))])
def step(b,kv,state,pos,mode='own'):
    # Each batch contains the midpoint and all signed directions for the same recipients.
    out=state
    for start in range(0,len(pos),48):
        ids=ar(min(48,len(pos)-start))+start
        m=len(ids);v=state[:,start:start+m]
        x=v.reshape(-1,1,s.H)
        idx=ids.repeat(len(v));p=pos[idx]
        src=idx^1 if mode=='kv' else idx
        mask=(ar(s.W)[None]<=p[:,None])[:,None,None]
        rot=tuple(a[0,p][:,None]for a in s.rot)
        hooks=[]
        def freeze_rms(mod,args,z):
            rms=(args[0].square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt().view(len(v),m,1,1)
            return z*(rms/rms[:1]).reshape(-1,1,1)
        def clamp(mod,args,z):
            return z[:m].repeat(len(v),1,1)
        if mode=='rms':
            hooks=[l.register_forward_hook(freeze_rms)for l in (b.input_layernorm,b.post_attention_layernorm)]
        if mode in ['att','mlp']:
            hooks=[(b.self_attn.o_proj if mode=='att'else b.mlp).register_forward_hook(clamp)]
        try:
            result=b(x,position_embeddings=rot,past_key_values=Cache(kv,src,p),attention_mask=mask,use_cache=False)[:,0]
            out[:,start:start+m].copy_(result.view_as(v))
        finally:
            for hook in hooks:hook.remove()
    return out
@t.no_grad()
def run(doc,tag):
    rows=doc['rows'];n=len(doc['records']);N=n*8
    D=doc['model']['blocks'];at=D-4
    x,p=runner.inputs([r['ids']for r in rows])
    j=ar(N);pos=p[:N];assert t.equal(pos,pos[j^1])
    audit={};stages=[];work={};saved={}
    for k in range(D):
        if k%4==0:check_write(R,8<<30)
        if k in [0,8,14]:early(x,p,rows,n,k)
        if k==14:
            freeze26(s.out);s.log('forecasts sealed at hs14',int(70*k/at))
        with s.layers(k)as(b,):
            if k<at:
                for h in x.split(32):h.copy_(b(h,position_embeddings=s.rot,use_cache=False))
                s.log('B'+str(k),int(70*(k+1)/at))
                continue
            h=x[j,pos]
            z,a,kv=natural(b,x,p,ar(len(x))<N,k>at)
            if k==at:
                v=inject(b,h,a[:N],z[:N],x[j,pos],n,audit)
                stages.append(read_stage(v))
                work={'allKV':v[:5].clone(),'allRMS':v[:5].clone()}
            else:
                for mode in ('att','mlp','kv','rms'):work[mode+str(k)]=v[:5].cpu()
                for name,state in list(work.items()):
                    kind={'allKV':'kv','allRMS':'rms'}.get(name,name[:-len(str(k))] if name.endswith(str(k))else 'own')
                    state=state.cuda()
                    step(b,kv,state,pos,kind)
                    if k==D-1:
                        saved[name]=cpu(last_score(state))
                        del work[name]
                    else:work[name]=state.cpu()
                    del state
                step(b,kv,v,pos)
                stages.append(read_stage(v))
            del z,a,kv,h
        t.cuda.empty_cache()
        s.log('B'+str(k),72+(k-at)*9)
    base=cpu(last_score(x[ar(len(x)),p]))
    stages=np.stack(stages)
    audit['native']=float(abs(stages[-1,0,13]-base[:N]).max())
    audit['rescue']=float(abs(stages[-1,0,11]-base[:N]).max())
    for name,vv in saved.items():
        if 'kv'not in name.lower():audit[name]=float(abs(vv[0]-stages[-1,0,0]).max())
    write(s.out/'audit.json',audit)
    assert max(audit.values())<.005 and np.isfinite(stages).all()and all(np.isfinite(a).all()for a in saved.values())
    np.save(s.out/'base.npy',base)
    np.save(s.out/'stages.npy',stages)
    np.savez(s.out/'clamps.npz',**saved)
def main(tag):
    check_write(R,10<<30)
    assert sha(ROOT/'tests/gpt5/p4726_retry.py')==read(R/'retry.json')['script']
    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4726);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,retry=sha(R/'retry.json'),start=time.strftime('%F %T'),seed=4726,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc,tag)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:main(sys.argv[1])

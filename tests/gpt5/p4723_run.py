"""Layer-streamed, input-locked interventions. Each suffix has its own unmodified prefix."""
from p4722_run import s,t,runner,cpu,gpu,ar,unit,trace,natural,replay,last_score,platform,traceback,run_serial
from p4723_predict import *
def midpoint(x):return x.mean(1,keepdim=True)
def parts(b,x):
    m=b.mlp;h=b.post_attention_layernorm(x)
    if hasattr(m,'gate_up_proj'):
        g,u=m.gate_up_proj(h).chunk(2,-1)
        g=m.activation_fn(g)
    else:
        g=m.act_fn(m.gate_proj(h));u=m.up_proj(h)
    return g,u
def split(b,x,att,z,clean,k,errs):
    # 0..7 bits = native attention, gate and up displacement (4,2,1); residual input fixed.
    g,u=parts(b,x+att);w=b.mlp.down_proj
    err=float((g*u-z).abs().max()/(z.abs().max()+1e-12))
    states=[]
    for i in range(8):
        A=att if i&4 else midpoint(att)
        G=g if i&2 else midpoint(g)
        U=u if i&1 else midpoint(u)
        states.append(x+A+w(G*U))
    q=x+midpoint(att)
    states.extend([q+b.mlp(b.post_attention_layernorm(q)),x+att+w(midpoint(z)),x+midpoint(att)+w(midpoint(z))])
    error=float((states[7]-clean).abs().max()/(1+clean.abs().max()))
    errs[str(k)]=[err,error]
    assert err<.0001 and error<.0001,(k,errs)
    return t.stack(states).flatten(1,4)
def rescue(b,z,clean,G,pred):
    # [genus, side, format, question, residual]
    w=b.mlp.down_proj.weight
    out=[clean];errors=[]
    for a,g in enumerate(G):
        val=z[...,g]
        dv=((val-val.flip(1))*.5)@w[:,g].T
        L=dv.norm(dim=-1,keepdim=True)
        step=t.nn.functional.normalize(dv[:,:,:,a:a+1],dim=-1)*L
        error=float((step.norm(dim=-1,keepdim=True)-L).abs().max()/L.max())
        errors.append(error)
        base=clean-dv
        out.extend([base,base+step,base+.5*step,base+step*gpu(pred['fixed'][a]).float()[:,None]])
        for r in ['h0','h8','h14']:
            gain=gpu(pred[r][:,:,a]).float()[:,None,:,:,None]
            out.append(base+step*gain)
        out.append(base-step*gain)
    assert max(errors)<1e-5
    return t.stack(out).flatten(1,4),errors
def avgname(x,rows,idx):
    ii=idx[:,:,0,0].flatten()
    mask=gpu([[r['lo']<=i<r['end']for i in range(s.W)]for r in rows[:idx.numel()]])[ii].float()
    return (mask[:,None]@x[ii]).squeeze(1).view(len(idx),2,s.H)/mask.sum(1).view(len(idx),2,1)
def cross(v):
    return trace(v.transpose(1,2).reshape(-1,2,4,v.shape[-1])).reshape(len(v),2,4,4)
@t.no_grad()
def run(doc,tag):
    rows=doc['rows'];pairs=read(R/'pairs.json')
    m=sum(p['role']=='test'for p in pairs);N=m*16
    idx=ar(N).view(m,2,2,4)
    assert all(r['form']=='name'and (r['i'],r['j'],r['f'],r['a'])==(i//16,i//8%2,i//4%2,i%4)for i,r in enumerate(rows[:N]))
    D=doc['model']['blocks'];b0=round(D*.85)
    x,p=runner.inputs([r['ids']for r in rows]);j=ar(N);pos=p[:N];ix=ar(len(x))<N
    assert (pos.view(m,16)==pos.view(m,16)[:,:1]).all()
    end=gpu([r['end']-1 for r in rows[:N]])
    G=gpu(np.load(prev/tag/f'groups{b0}.npz')['ids'][:4])
    H=[];B=[];Z=[];direct=[];ops={};audit={};pf=[];U=[]
    for k in range(D):
        if k%4==0:check_write(R,8<<30)
        h=x[j,pos].view(*idx.shape,-1)
        if k in (0,8,14):
            np.savez(s.out/f'h{k}.npz',name=cpu(avgname(x,rows,idx)),last=cpu(h))
            if k==14:
                pred=save_forecast(tag)
                s.log('sealed hs14',int(k*95/D))
        check=x[j,end].view(*idx.shape,-1)
        pf.append(float((check-check[:,:,:1,:1]).abs().max()))
        with s.layers(k)as(b,):
            z,att,kv=natural(b,x,p,ix,bool(ops))
            for v in ops.values():replay(b,kv,v,pos)
            del kv
            clean=x[j,pos].view_as(h)
            zz=z[:N].view(*idx.shape,-1);a=att[:N].view_as(h)
            g,u=parts(b,h+a)
            H.append(cross(clean));B.append(cross(a));Z.append(cross(zz))
            U.append([cross(g),cross(u),cross(clean-h-a)])
            direct.append(cpu(t.stack([v.norm(dim=-1)for v in (a,zz,clean-h-a)])))
            if k==b0:
                ops['gain'],audit['norm']=rescue(b,zz,clean,G,pred)
            if k in (D-4,D-1):
                ops[f'ab{k}']=split(b,h,a,zz,clean,k,audit)
                np.savez(s.out/f'raw{k}.npz',z=cpu(zz),attention=cpu(a))
            del z,zz,g,u,a,att,check,clean,h
        s.log('B'+str(k),int(95*(k+1)/D))
    base=cpu(last_score(x[ar(len(x)),p]))
    np.savez(s.out/'natural.npz',base=base,hs=H,att=B,z=Z,gate_up_mlp=U,norms=direct)
    audit['prefix']=max(pf)
    for key,v in ops.items():
        scores=cpu(last_score(v)).reshape(len(v),m,2,2,4,17)
        err=float(abs(scores[0 if key=='gain'else 7].reshape(N,17)-base[:N]).max())
        audit['replay_'+key]=err
        np.save(s.out/(key+'.npy'),scores)
    write(s.out/'audit.json',audit)
    assert max(v for k,v in audit.items()if k.startswith(('prefix','replay')))<.005,audit
def main(tag):
    check_write(R,10<<30)
    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4723);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4723,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

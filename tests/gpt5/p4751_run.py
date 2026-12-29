"""Fixed native query, recipient RoPE, paired name K/V, propagation and counterfactual ablation."""
import importlib
from p4747_run import *
from p4751_panel import *
from p4751_predict import predict
from p4726_run import step
arms=['own','peerK','peerV','peerKV','noCov','shuffle','lastFixed','firstFixed','matched','restore','nativeV','nativeJoint','ropeOnly','true','wrong','trueBroken','wrongBroken','nativeLast','nativeFirst']
def permute(rows):
    rng=np.random.default_rng(4751)
    out=[]
    for r in rows:
        pos=r['N'];m=[]
        for group in [pos,pos[:-1],pos[1:]]:
            q=list(range(s.W))
            if len(group)>1:
                ids=rng.permutation(group)
                for i,j in zip(ids,np.roll(ids,1)):q[i]=int(j)
            m.append(q)
        out.append(m)
    return gpu(out)
def mapping(rows):
    idx=[];donor=[]
    for i,r in enumerate(rows):
        loc=r['N'];assert loc==list(range(loc[0],loc[-1]+1))
        idx.append(loc+[0]*(12-len(loc)))
        a=[]
        for flip in range(4):
            d=rows[i^flip]['N'];v=list(range(s.W))
            for j,l in enumerate(loc):
                h=round(j*(len(d)-1)/(len(loc)-1))if len(loc)>1 else len(d)-1
                v[l]=d[h]
            a.append(v)
        donor.append(a)
    return gpu(idx),gpu(donor),gpu([[j in r['N'] for j in range(s.W)]for r in rows])
def fixed(b,pre,p,kv,orig,links,test,audit,perms):
    layer=b.self_attn;net=importlib.import_module(layer.__module__)
    pos,mapto,mask=links
    def rope(z,inds):
        return net.apply_rotary_pos_emb(z,z,*(a[0,inds]for a in s.rot))[0]
    def expand(v):return v.repeat_interleave(layer.num_key_value_groups,dim=1)
    states=[];aa=[];vv=[];power=[];diff=[]
    for off in range(0,len(p),48):
        sl=slice(off,off+48);end=p[sl];n=len(end);ix=ar(n);loc=pos[sl]
        qidx=ar(s.W)[None].expand(n,-1)
        x=pre[sl];r=b.input_layernorm(x)
        def project(proj,norm):
            y=proj(r).reshape(n,s.W,-1,layer.head_dim).transpose(1,2)
            return norm(y)
        q=rope(project(layer.q_proj,getattr(layer,'q_norm',lambda a:a)),qidx)[ix,:,end]
        raw=project(layer.k_proj,getattr(layer,'k_norm',lambda a:a))
        k,v=[a[sl]for a in kv];take=mask[sl,None,:,None]
        def move(y,flip,rot):
            z=y[ix^flip].gather(2,mapto[sl,flip][:,None,:,None].expand_as(y))
            return t.where(take,rope(z,qidx)if rot else z,k if rot else v)
        def alpha(z):
            score=t.einsum('bhd,bhwd->bhw',q,expand(z))*layer.scaling
            return score.masked_fill((qidx>end[:,None])[:,None],-t.inf).softmax(-1)
        def mul(a,z):return t.einsum('bhw,bhwd->bhd',a,expand(z)).flatten(1)
        a=alpha(k);peer=alpha(move(raw,2,True));vp=move(v,2,False)
        da=peer-a;dv=vp-v
        base=mul(a,v);sel=mul(da,v);content=mul(a,dv);joint=mul(da,dv)
        def perm(u,h):
            wh=perms[sl,h][:,None]
            if u.ndim==4:wh=wh[:,:,:,None]
            return u.gather(2,wh.expand_as(u))
        mean=dv.sum(2,keepdim=True)/take.sum(2,keepdim=True)
        flat=mul(da,mean*take)
        cov=joint-flat
        permuted=[mul(da,perm(dv,h))-flat for h in range(3)]
        paired=mul(peer,vp)
        y=[base,mul(peer,v),mul(a,vp),paired,paired-cov]
        if test:
            eq=F.normalize(permuted[0],dim=-1)*cov.norm(dim=-1,keepdim=True)
            y.extend([paired-cov+w for w in permuted+[eq]])
            # match both branches simultaneously to restore the same dot product
            y.extend([mul(perm(peer,0),perm(vp,0)),mul(a,perm(v,0)),mul(perm(a,0),perm(v,0))])
            # keep content fixed and move only the name keys' rotary position; restore original name mass
            p2=alpha(t.where(take,rope(raw,perms[sl,0]),k))
            def mass(b):return (b*take[...,0]).sum(2,keepdim=True)
            posA=t.where(take[...,0],p2*(mass(a)/mass(p2).clamp_min(1e-20)),a)
            at,aw=[alpha(move(raw,q,True))for q in (1,3)]
            vt,vw=[move(v,q,False)for q in (1,3)]
            y.extend([mul(posA,v),mul(at,vt),mul(aw,vw),mul(at,perm(vt,0)),mul(aw,perm(vw,0)),mul(a,perm(v,1)),mul(a,perm(v,2))])
        att=layer.o_proj(t.stack(y))
        gap=att[3]-att[2]-att[1]+att[0]
        err=(gap-F.linear(joint,layer.o_proj.weight)).abs().max()
        ref=F.scaled_dot_product_attention(q[:,:,None],expand(move(raw,2,True)),expand(vp),
                attn_mask=(qidx<=end[:,None])[:,None,None],scale=layer.scaling)
        diff.append(t.stack([err,(att[0]-orig[sl]).abs().max(),(rope(raw,qidx)-k).abs().max(),(att[3]-att[4]-F.linear(cov,layer.o_proj.weight)).abs().max(),
                            (layer.o_proj(ref.flatten(1))-att[3]).abs().max()]))
        power.append(t.stack([w.square().sum(-1)for w in (joint,flat,cov,permuted[0],permuted[1],permuted[2])]))
        if test:
            audit[-1].append(cpu(t.stack([(att[9]-att[3]).abs().max(),(att[11]-att[0]).abs().max(),(perm(v,0).mean(2)-v.mean(2)).abs().max(),
                ((posA-a)*take[...,0]).sum(-1).abs().max(),((perm(peer,0)-peer)*take[...,0]).sum(-1).abs().max(),
                ((eq.norm(dim=-1)-cov.norm(dim=-1)).abs()/(1+cov.norm(dim=-1))).max()])))
        # Scatter donor values back to recipient-relative locations, excluding all padding.
        aa.append(da.gather(2,loc[:,None].expand(-1,a.shape[1],-1))*(loc>0)[:,None])
        vv.append(dv.gather(2,loc[:,None,:,None].expand(-1,dv.shape[1],-1,dv.shape[3]))*(loc>0)[:,None,:,None])
        # Complete native residual/MLP path; GLM has two extra post norms.
        z=x[ix,end][None]+getattr(b,'post_self_attn_layernorm',lambda z:z)(att)
        z=z+getattr(b,'post_mlp_layernorm',lambda z:z)(b.mlp(b.post_attention_layernorm(z)))
        states.append(z)
    audit[0].append(cpu(t.stack(diff).amax(0)))
    return t.cat(states,1),cpu(t.cat(aa)),cpu(t.cat(vv)),cpu(t.cat(power,1))

def capture(doc,test):
    tag='test'if test else'train';rows=doc[tag]
    x,p=runner.inputs([r['ids']for r in rows])
    links=mapping(rows);idx=ar(len(p));depth=doc['model']['blocks'];sites=doc['probe']
    perms=permute(rows);np.save(s.out/(tag+'Perm.npy'),cpu(perms))
    states=[];attn=[];content=[];power=[];audit=[[],[]];err=[];trace={}
    for j in range(depth):
        if j in (0,8,14):
            pos=links[0]
            np.save(s.out/f'{tag}H{j}.npy',cpu(x[idx[:,None],pos]*(pos>0)[:,:,None]))
            if test and j==14:
                predict(s.out,doc)
                files=[*s.out.glob('forecast*.npz'),s.out/'kernels.npz',s.out/'train.npz']
                write(s.out/'prediction.json',dict(when=time.strftime('%F %T'),boundary='before test B14',sha={f.name:sha(f)for f in files}))
                log('sealed',51)
        with s.layers(j)as(b,):
            if j<sites[0]:advance(b,x)
            else:
                pre=x.clone()if j in sites else None
                _,orig,kv=natural(b,x,p,idx>=0,True)
                for v in states:step(b,kv,v,p)
                if j in sites:
                    st,a,d,w=fixed(b,pre,p,kv,orig,links,test,audit,perms)
                    states.append(st);attn.append(a);content.append(d);power.append(w)
                    del pre,st
                for site,v in zip(sites,states):
                    err.append(measure(v[0],x[idx,p]))
                    trace[f'{site}_{j}']=cpu(last_score(v))
                del kv
        log(tag+' B'+str(j),(34 if test else 0)+int((62 if test else 32)*(j+1)/depth))
    check=dict(zip(['product','attention','rope','noCov','sdpa'],map(float,np.max(audit[0],0))))
    if test:
        check.update(zip(['restore','joint','value','mass','alpha','equalNorm'],map(float,np.max(audit[1],0))))
    check.update(replay=max(err),score=max(measure(last_score(v[0]),last_score(x[idx,p]))for v in states))
    write(s.out/(tag+'Audit.json'),check)
    assert max(check.values())<.01,check
    for name,values in [('A',attn),('V',content)]:np.save(s.out/(tag+name+'.npy'),np.stack(values,1))
    np.save(s.out/(tag+'Power.npy'),np.stack(power))
    np.savez(s.out/(tag+'Trace.npz'),**trace)
    del x,orig
    t.cuda.empty_cache();record(t.cat(states),tag)
    log(tag+' scored',99 if test else 33)
@t.no_grad()
def run(doc):
    write(s.out/'arms.json',dict(train=arms[:5],test=arms,probes=doc['probe']))
    for flag in (False,True):
        capture(doc,flag);gc.collect();t.cuda.empty_cache()
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4751);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4751,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])

from p4593_gpu import *
@t.inference_mode()
def run(p,d):
    r=Trial(p,d)
    cases=np.array(jsonread(D/'panel.json')['cases'])[48:].reshape(30,12,6)[:,:2].reshape(60,6)
    np.save(d/'cases.npy',cases)
    sel=t.tensor(cases,device='cuda')
    rec=sel[:,0].repeat_interleave(36)
    kd=sel.repeat_interleave(6,dim=1).flatten()
    vd=sel.repeat(1,6).flatten()
    x=r.x;I=r.I;n=len(I);W=r.W
    B=72;stop=40;arms=1
    targetheads=[39,19,36,22,38]
    ctrl=np.random.default_rng(4593).choice([j for j in range(40)if j not in targetheads],5,replace=False).tolist()
    print('matched control',ctrl,flush=True)
    doses=[]
    # Exact question positions. The prefix before the question cannot depend on a question-side intervention.
    def warp(data,ix,src,normalize=False):
        frac=((r.pos-r.lo[ix,None]).float()/(r.end[ix]-r.lo[ix]-1).clamp_min(1)[:,None]).clamp(0,1)
        off=r.lo[src,None]+frac*(r.end[src]-r.lo[src]-1)[:,None]
        z0=data[src[:,None],off.floor().long()]
        z1=data[src[:,None],off.ceil().long()]
        beta=(off-off.floor())[...,None,None]
        y=t.lerp(z0,z1,beta)
        if normalize:
            mag=t.lerp(norm(z0),norm(z1),beta)
            y=F.normalize(y,dim=-1)*mag
        return t.where(((ix!=src)[:,None]&r.name[ix])[...,None,None],y,data[ix]).transpose(1,2)
    norm=lambda v:t.linalg.vector_norm(v,dim=-1,keepdim=True)
    U=t.stack([q.mean(0)for q in r.colors.split(list(map(len,r.hues)),0)])*r.net.net.model.norm.weight
    def frame(h):return F.linear(h,U)

    for l in range(stop):
        with r.net.block(l)as L:
            L.float().requires_grad_(False);O=L.self_attn.o_proj
            if l==8:state=x[rec[:,None],r.at[rec]].clone()
            if l>=8:
                rawK,rawV=[cat(list(z)).transpose(1,2).contiguous()for z in zip(*[r.parts(L,h)[1:]for h in x.split(32)])]
                original=t.empty((n,7,1),device='cuda')
                def project(a,v):return O((a@v.repeat_interleave(5,1)).transpose(1,2).reshape(len(a),a.shape[2],-1))
                # Keep clean pre-block states while computing question-only replacements.
                x0=x.clone();logs=[];probe=[];qbase=[];kbase=[];gate0=[];up0=[]
            for start in range(0,n,32):
                ix=I[start:start+32];u=x[ix];ii=I[:len(ix)];at=r.at[ix]
                q,k,v=r.parts(L,u);q,k=r.rotate(q,k)
                z=F.scaled_dot_product_attention(q,k,v.repeat_interleave(5,1),is_causal=True)
                att=O(z.transpose(1,2).reshape_as(u))
                post=u+att
                x[ix]=post+L.mlp(L.post_attention_layernorm(post))
                if l>=8:
                    qq=q.transpose(1,2)[ii[:,None],at].transpose(1,2)
                    a=((qq@k.transpose(2,3))*L.self_attn.scaling).masked_fill(r.pos[:,None,None,:]>at[:,None,:,None],-t.inf).softmax(-1)
                    qbase.append(qq[:,:,-1:]);kbase.append(k)
                    base=L.post_attention_layernorm(post[ii,r.end[ix]+6])
                    gate0.append(L.mlp.act_fn(L.mlp.gate_proj(base)))
                    up0.append(L.mlp.up_proj(base))
                    original[ix]=norm(project(a*r.name[ix,None,None,:],v))
            if l>=8:
                qref,kref,gref,uref=map(cat,[qbase,kbase,gate0,up0])
                forks=[[],[]]
                for start in range(0,arms*len(rec),B):
                    sub=slice(start,start+B);part=start%len(rec);pick=slice(part,part+B);ix=rec[pick];at=r.at[ix];ii=I[:len(ix)]
                    u=x0[ix];dest=(ii[:,None],at);u[dest]=state[sub]
                    q0,k0,v=r.parts(L,u);q,k=r.rotate(q0,k0)
                    qq=q.transpose(1,2)[dest].transpose(1,2)
                    mask=r.name[ix,None,None,:]
                    visible=r.pos[:,None,None,:]<=at[:,None,:,None]
                    def attn(key):
                        return ((qq@key.transpose(2,3))*L.self_attn.scaling).masked_fill(~visible,-t.inf).softmax(-1)
                    A=attn(k);seg=A*mask
                    pk=warp(rawK,ix,kd[pick],True);pv=warp(rawV,ix,vd[pick])
                    _,k2=r.rotate(q0,pk)
                    km=t.where(mask.transpose(-1,-2),k2,k)
                    aa=attn(km);seg2=aa*mask
                    mass=seg.sum(-1,keepdim=True);newmass=seg2.sum(-1,keepdim=True)
                    new=project(seg2*(mass/newmass.clamp_min(1e-20)),pv)
                    target=original[ix];scale=target/norm(new).clamp_min(1e-15)
                    adjusted=new*scale
                    err=((norm(adjusted)-target).abs()/target.clamp_min(1e-10)).amax((1,2))
                    non=A*(~mask)
                    write=adjusted
                    result=project(non,v)+write
                    post=state[sub]+result;mlp=L.mlp(L.post_attention_layernorm(post))
                    state[sub]=post+mlp
                    if l==8:
                        oldAV=seg@v.repeat_interleave(5,1)
                        newAV=(seg2*(mass/newmass.clamp_min(1e-20)))@pv.repeat_interleave(5,1)
                        def restore(h):
                            z=newAV.clone();z[:,h]=oldAV[:,h]
                            return F.normalize(O(z.transpose(1,2).reshape(len(z),7,-1)),dim=-1)*target
                        clean=restore(targetheads)
                        ctrl0=restore(ctrl)
                        unit=F.normalize(adjusted,dim=-1)
                        tmp=ctrl0-adjusted
                        ortho=tmp-unit*(tmp*unit).sum(-1,keepdim=True)
                        gap=(norm(clean-adjusted)/target.clamp_min(1e-10)).clamp(0,2)
                        cos=1-gap*gap/2
                        length=gap*t.sqrt((1-gap*gap/4).clamp_min(0))
                        matched=target*(cos*unit+length*F.normalize(ortho,dim=-1,eps=1.e-16))
                        rr=((kd[pick]==ix)&(vd[pick]==ix))[:,None,None]
                        clean=t.where(rr,adjusted,clean);matched=t.where(rr,adjusted,matched)
                        doses.append(cpu(t.cat([norm(v0)/target.clamp_min(1e-10) for v0 in [clean-adjusted,matched-adjusted,tmp,matched,clean]],-1)))
                        for f,patch in enumerate([clean,matched]):
                            a1=post-adjusted+patch
                            a2=a1+L.mlp(L.post_attention_layernorm(a1))
                            forks[f].append(t.where(rr,state[sub],a2))
                    if l==34 and start<len(rec):
                        live=L.post_attention_layernorm(post[:,-1])
                        g=L.mlp.act_fn(L.mlp.gate_proj(live));u=L.mlp.up_proj(live)
                        for f,z in enumerate([g*uref[ix],gref[ix]*u]):
                            a1=state[sub].clone()
                            a1[:,-1]=post[:,-1]+L.mlp.down_proj(z)
                            forks[f].append(a1)
                if l in (8,34):
                    state=cat([state,cat(forks[0]),cat(forks[1])])
                    arms+=2
        if l%2==1:r.log('B'+str(l),l+1,41)
    y=cpu(r.scores(state[:,-1])).reshape(5,60,6,6,11);dose=np.concatenate(doses)
    old=verified('test1')
    z=np.load(old/'scores.npz')['y'].reshape(30,12,6,6,11)[:,:2].reshape(60,6,6,11)
    drift=float(abs(y[0]-z).max());rr=float(abs(y[:,:,0,0]-z[:,0,0]).max())
    rel=float(abs(dose[...,0]-dose[...,1]).max());mag=float(abs(dose[...,3:]-1).max())
    print(drift,rr,rel,mag,flush=True)
    np.savez(d/'causal.npz',y=y,dose=dose,ctrl=ctrl)
    need(np.isfinite(y).all()and max(drift,rr)<.0002 and max(rel,mag)<.001,'replay')
    r.log('done',41,41)
if __name__=='__main__':
    tag=sys.argv[1];guard93();p=initial82(tag)
    need(p['snapshot']==ix['snapshot']and p['choices']==ix['choices'],'model')
    docs=['panel.json','protocol.md','causal.md','seal.json','pred.npz','devHeads.json','test1/local/index.json']
    p.update(phase=4593,parent=sha92,design=dict(docs={k:sha(D/k)for k in docs},offline=True,precision='FP32'))
    for f in Path(__file__).parent.glob('p4593_*.py'):p['code'][f.name]=sha(f)
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D;b.gpu(p,run)

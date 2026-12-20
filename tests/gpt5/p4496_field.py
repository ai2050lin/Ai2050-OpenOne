"""FP32 finite residual increments with independent switches at the original name positions."""
from p4496_base import *
def norm(t,n,x,dx,finite):
    y,dy=tr.norm(t,n,x,dx)
    v=x+dx
    full=v*(n.weight*((v*v).mean(-1,keepdim=True)+n.variance_epsilon).rsqrt())-y
    return y,t.where(finite,full,dy)
def operands(t,net,layer,x,dx,angles,pre,flags):
    b0,n,r,d=dx.shape
    a=layer.self_attn
    u,du=norm(t,layer.input_layernorm,x[:,:,None],dx,flags['R'])
    def pair(mod,ln=None):
        def proj(v):return mod(v).reshape(b0*n,v.shape[2],-1,128).transpose(1,2)
        y,z=proj(u),proj(du)
        if ln is not None:y,z=norm(t,ln,y,z,flags['A'])
        return y,z
    q,dq=pair(a.q_proj,a.q_norm);k,dk=pair(a.k_proj,a.k_norm);v,dv=pair(a.v_proj)
    rot=[z.flatten(0,1)[:,None] for z in angles]
    q,k=net.rotate(q,k,*rot);dq,dk=net.rotate(dq,dk,*rot)
    def arrange(z):
        if z.shape[1]!=40:z=z.repeat_interleave(net.G,1)
        return z.reshape(b0,n,40,-1,128).permute(0,2,3,1,4)
    q,k,v,dq,dk,dv=map(arrange,(q,k,v,dq,dk,dv))
    kk,vv=[t.cat([z.expand(b0,-1,-1,-1)[:,:,None],u],3) for z,u in zip(pre,(k,v))]
    mask=t.ones(n,kk.shape[3],device='cuda',dtype=t.bool).tril(kk.shape[3]-n)
    useA=flags['A'][...,None]
    s=q@kk.transpose(-2,-1)
    ds=dq@kk.transpose(-2,-1)
    ds[..., -n:]+=(q+useA* dq)@dk.transpose(-2,-1)
    def prob(z):return (z*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
    w=prob(s)
    dw=t.where(useA,prob(s+ds)-w,(ds-(ds*w).sum(-1,keepdim=True))*w*a.scaling)
    base=w@vv
    delta=dw@vv+(w+useA*dw)[..., -n:]@dv
    def join(z):return z.permute(0,3,2,1,4).reshape(b0,n,-1,5120)
    y=x[:,:,None]+a.o_proj(join(base))
    dy=dx+a.o_proj(join(delta))
    return y,dy,mask
def nonlinear(t,l,layer,g,u,dg,du,flags,meta):
    s=g.sigmoid()
    lin=s*(1+g*(1-s))*u*dg+g*s*du
    d=layer.mlp.act_fn(g+dg)*(u+du)-layer.mlp.act_fn(g)*u
    return t.where(flags['M'],d,lin)
def advance(t,net,l,layer,x,dx,angles,pre,flags,check,gate,meta):
    y,dy,mask=operands(t,net,layer,x,dx,angles,pre,flags)
    h,dh=norm(t,layer.post_attention_layernorm,y,dy,flags['R'])
    m=layer.mlp
    g,u=m.gate_proj(h),m.up_proj(h)
    dg,du=m.gate_proj(dh),m.up_proj(dh)
    dz=gate(t,l,layer,g,u,dg,du,flags,meta)
    z=dy+m.down_proj(dz)
    if check is not None:
        def ref(xs):
            q,k,v=net.qkv(layer,xs,angles)
            def add(p,x0):return t.cat([p.expand(len(xs),-1,-1,-1),x0],2)
            w=((q@add(pre[0],k).transpose(-2,-1))*layer.self_attn.scaling).masked_fill(~mask,-t.inf).softmax(-1)
            v0=xs+layer.self_attn.o_proj((w@add(pre[1],v)).transpose(1,2).flatten(2))
            return v0+m(layer.post_attention_layernorm(v0))
        full=ref(x+dx[:,:,check])-ref(x)
        err=float((z[:,:,check]-full).norm()/full.norm().clamp_min(1e-10))
    else:err=None
    return z,err
def flags0(t,arms,l):
    kinds=[a['rule'] if a['start']<=l<a['end'] else '' for a in arms]
    return {k:t.tensor([k in s for s in kinds],device='cuda')[None,None,:,None] for k in 'RAM'}
def collect(d,q,arms,gate=nonlinear,meta=None):
    t,old,log=runner(d);nArm=len(arms)
    t.set_num_threads(3)
    with t.no_grad():
        net=old.Stream(q['snapshot'])
        states,meta0,row,col,valid,bins,angles,mat,devpos,h=tr95.setup(t,old,net,q)
        def take(xs):return t.cat(xs)[row[:,None],col]
        need(min(parent.ram())>2**30*6+680*10*nArm*5120*4,'RAM')
        # Host workspace. Only one small name batch and layer live on CUDA.
        buf=t.zeros((680,10,nArm,5120),dtype=t.float32,device='cpu')
        sizes=valid.sum(-1).cpu().numpy()
        groups=[]
        for start in (0,340):
            order=np.argsort(sizes[start:start+340],kind='stable')+start
            for j in range(0,340,12):
                ids=order[j:j+12].copy()
                groups.append((start//340,t.from_numpy(ids),t.tensor(ids,device='cuda'),int(sizes[ids].max())))
        dose=t.tensor([a['dose'] for a in arms],device='cuda')[None,None,:,None]
        spin=t.tensor([a.get('spin',False) for a in arms],device='cuda')[None,None,:,None]
        full=next(i for i,a in enumerate(arms) if a['key']=='joint')
        errs=[];changes=[];curve=[]
        for l in range(31):
            with net.block(l) as layer:
                layer.requires_grad_(False)
                if l<5:
                    tr95.clean(t,old,layer,states,meta0,False)
                    if l==4:log('prefix',5,31)
                    continue
                x=take(states)
                flags=flags0(t,arms,l)
                if l in HEAD:
                    a=layer.self_attn;p=128*(HEAD[l]//net.G);sl=slice(p,p+128)
                    ln=layer.input_layernorm
                    val=a.v_proj(ln(x))[...,sl].float()
                    orig=t.tensor(packet(l,q)[2],device='cuda',dtype=t.float32)[row]
                    need(t.equal(val[valid],orig[valid]),'V parity')
                    out=t.zeros((680,10,nArm,128),device='cuda')
                    w=a.v_proj.weight[sl].float()
                    for _,ii,ix,n in groups:
                        _,dv=norm(t,ln,x[ix,:n,None].float(),buf[ii,:n].cuda(),flags['R'])
                        out[ix,:n]=(dv@w.T)*valid[ix,:n,None,None]
                    changes.append(merge(t,q,l,out))
                    del out
                if l==30:break
                pref=[]
                for start in [0,340]:
                    r=int(row[start]);u=int(col[start,0]);r0=r%8
                    _,k,v=net.qkv(layer,states[r//8],meta0[r//8][1])
                    pref.append(tuple(z[r0:r0+1,:,u-int(h[start]):u].float() for z in (k,v)))
                mids,pre=tr95.clean(t,old,layer,states,meta0,l<13)
                if l<13:
                    mu=mat@t.cat(mids[:DEV//8])[devpos].float()
                    sub=-.5*(take(mids).float()-mu[bins.clamp_max(99)])
                    del mu
                del mids,pre
                layer.float()
                e=t.empty((680,nArm),device='cuda')
                for j,(g,ii,ix,n) in enumerate(groups):
                    z=buf[ii,:n].cuda()
                    if l>5:
                        z,err=advance(t,net,l,layer,x[ix,:n].float(),z,
                                tuple(a0[ix,:n] for a0 in angles),pref[g],flags,full if j==0 else None,gate,meta)
                        if j==0:
                            need(err<.001,'finite local '+str([l,err]))
                            errs.append(err)
                    if l<13:
                        add=sub[ix,:n,None]
                        z+=dose*t.where(spin,add.roll(1,-1),add)
                    z*=valid[ix,:n,None,None]
                    buf[ii,:n]=z.cpu()
                    e[ix]=z.square().sum((1,3))
                curve.append(e.cpu().numpy())
                if l<13:del sub
                del x,pref,z
                if l in (6,10,13,20,26,28,29):t.cuda.empty_cache()
                log('B'+str(l),l+1,31)
        out=np.concatenate(changes,-1)
        need(np.isfinite(out).all(),'finite V')
        np.save(d/'estimate.npy',out)
        np.save(d/'energy.npy',np.stack(curve))
        save(d/'source.json',dict(grid=digest(q),arms=arms,errors=errs))
        log('V',31,31)

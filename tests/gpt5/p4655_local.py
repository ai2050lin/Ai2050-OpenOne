"""Exact pullback along the natural seed and controlled single-layer probes at fixed terminal input."""
from p4655_cal import *
def one(l,x,g,k):
    seen={};handles=[]
    def tap(key,mod):
        def hook(m,args,out):seen[key]=(args[0],out)
        handles.append(mod.register_forward_hook(hook))
    tap('A',l.input_layernorm);tap('M',l.post_attention_layernorm)
    if s.tag=='glm':
        branch=['gu'];tap('gu',l.mlp.gate_up_proj)
    else:
        branch=['gate','up']
        tap('gate',l.mlp.gate_proj);tap('up',l.mlp.up_proj)
    if k==0:
        for name,mod in zip('qkv',triple(l)):tap(name,mod)
    try:out=s.block(l,x)
    finally:
        for h in handles:h.remove()
    mid=seen['M'][0]
    args=[x,mid,seen['A'][1],seen['M'][1]]+[seen[n][1]for n in branch]
    if not k:args.extend(seen[n][1]for n in 'qkv')
    gx,gm,da,dm,*du=t.autograd.grad(out,args,g)
    if s.tag=='glm':
        bg,bu=du[0].chunk(2,-1)
        wg,wu=l.mlp.gate_up_proj.weight.chunk(2,0)
    else:
        bg,bu=du[:2];wg,wu=l.mlp.gate_proj.weight,l.mlp.up_proj.weight
    with t.no_grad():
        ag=bg@wg;au=bu@wu
        def split(mod,a,z):
            r=t.rsqrt(a.square().mean(-1,keepdim=True)+mod.variance_epsilon)
            v=z*mod.weight
            corr=-(r*a)*((r*a)*v).mean(-1,keepdim=True)
            return v,corr,r
        va,ca,ra=split(l.input_layernorm,x,da)
        _,cm,rm=split(l.post_attention_layernorm,mid,dm)
        vg=ag*l.post_attention_layernorm.weight
        vu=au*l.post_attention_layernorm.weight
        def rel(a,b):return norm(a-b)/norm(a).clamp_min(1e-15)
        errors=t.stack([rel(dm,ag+au),rel(gm,g+rm*(vg+vu+cm)),rel(gx,gm+ra*(va+ca)),rel(gx,g+rm*(vg+vu+cm)+ra*(va+ca))],1)
        return gx,[g,va,vg,vu,ca,cm,ra,rm],errors,t.cat(du[-3:],-1)if k==0 else None
def unitv(x):return t.nn.functional.normalize(x.double(),dim=-1)
def take(z,last):
    return z[t.arange(len(z),device=C),last]
def run():
    rows,ds=start()
    n=len(ds);rr=[rows[o['a']*8+k]for o in ds for k in test]
    x,last,im=tensors(rr);mask=s.span(rr)
    gold=np.array([o['gold']for o in ds])
    match=np.arange(n)^1
    shifts=[k for k in range(1,n) if (gold!=np.roll(gold,k)).all()]
    assert len(shifts)
    other=np.roll(np.arange(n),shifts[0])
    assert (gold==gold[match]).all()
    # For each recipient, inject donors' seeds. Re-index outputs to compare identical seeds.
    order=np.stack([np.arange(n),match,other]);inverse=np.argsort(order,axis=1)
    np.savez(s.out/'donors.npz',order=order,inverse=inverse)
    bank=[]
    with t.no_grad():
        for k in range(40):
            bank.append(x.clone());s.fwd(x,k,48)
            if k%5==4:s.log('test fwd B'+str(k),int((k+1)*.6))
    z=s.score(x.requires_grad_(),last)
    grad=t.autograd.grad(f(z,t.ones(len(rr),device=C,dtype=t.long)).sum(),x)[0]
    np.save(s.out/'scores.npy',arr(z).reshape(n,4,11))
    records=[];err=[];top=[];names=[];D=[]
    for k in reversed(range(40)):
        x=bank.pop()
        base=take(grad,last).reshape(n,2,2,-1)[:,:,0]
        probe=base[t.tensor(order,device=C)].unsqueeze(3).expand(-1,-1,-1,2,-1).reshape(3,len(x),s.H)
        pieces=[];effects=[];onames=[];errors=[]
        with s.layers(k)as (l,):
            for i in range(0,len(x),8):
                a=slice(i,min(i+8,len(x)))
                size=len(x[a]);g=t.zeros(4,size,s.W,s.H,device=C)
                g[0]=grad[a]
                g[1:,t.arange(size,device=C),last[a]]=probe[:,a]
                m=x[a].repeat(4,1,1).requires_grad_()
                v,p,er,d=one(l,m,g.flatten(0,1),k)
                if not k:D.append(s.pool(d[:size],mask[a]))
                grad[a]=v[:size]
                errors.append(er)
                out=take(v,last[a].repeat(4)).reshape(4,size,-1)
                effects.append(out)
                onames.append(s.pool(v,mask[a].repeat(4,1)).reshape(4,size,-1))
                # Save natural and common-seed local terms at the last position only.
                pieces.append([take(h[:2*size],last[a].repeat(2)).reshape(2,size,-1) for h in p])
                del v,m,p,d
        e=t.cat(errors).amax(0)
        assert t.isfinite(e).all() and e.max()<.002,(k,e)
        err.append(arr(e))
        terms=[t.cat(v,1)for v in zip(*pieces)]
        # Retain relative contributions, including scales and both the gate and up derivatives.
        g,va,vg,vu,ca,cm,ra,rm=terms
        raw=t.cat(effects,1)
        assert t.isfinite(raw).all()
        if k in [0,4,8,13,14,19,20,25,26,31,32,39]:
            np.savez(s.out/('local%d.npz'%k),g=arr(g),att=arr(va),gate=arr(vg),up=arr(vu),ca=arr(ca),cm=arr(cm),ra=arr(ra),rm=arr(rm))
        def pair(v):return v.double().reshape(2,n,2,2,-1)
        G,A,V,U,Ca,Cm,Ra,Rm=map(pair,terms)
        X=pair(raw[:2]);L=X.norm(dim=-1,keepdim=True)
        def dif(v):return v[:,:,:,0]-v[:,:,:,1]
        def avg(v):return v.mean(3)
        # Exact symmetric identity Delta(r*v) = avg(r)*Delta(v) + Delta(r)*avg(v).
        def decompose(div):
            a,b,c,d,f0=[h/div for h in (A,V,U,Ca,Cm)]
            return t.stack([dif(G/div),avg(Ra)*dif(a),avg(Rm)*dif(b),avg(Rm)*dif(c),
               dif(Ra)*avg(a)+dif(Rm)*avg(b+c),dif(Ra*d),dif(Rm*f0)],-2)
        delta=dif(X/L);parts=decompose(L)
        angular=.5*(parts*delta.unsqueeze(-2)).sum(-1)
        total=.5*delta.square().sum(-1)
        inherited=.5*dif(unitv(G)).square().sum(-1)
        assert (total-angular.sum(-1)).abs().max()<.0001
        change=decompose(1.)
        # Local fixed-seed difference in raw Jacobian output. Gram keeps cancellations.
        gram=change@change.mT
        assert t.isfinite(gram).all()
        records.append([arr(v)for v in [total,inherited,angular,gram]])
        # Matched seed and endpoint for ALL workpoints; identity removed.
        writes=(raw[1:]-probe).reshape(3,n,2,2,-1)
        on=t.cat(onames,1)[1:].reshape(3,n,2,2,-1)
        def reuse(v):
            h=t.stack([v[i,t.tensor(inverse[i],device=C)] for i in range(3)])
            a=unitv(h)
            ref=a[0,:,:,0]
            co=(a*ref[None,:,:,None,:]).sum(-1)
            return arr(t.stack([co,h.double().norm(dim=-1)],-1))
        top.append(reuse(writes));names.append(reuse(on))
        if k%3==0:s.log('test VJP B'+str(k)+' err=%.2g'%float(e.max()),24+int((40-k)*1.85))
    np.savez(s.out/'local.npz',**{key:np.stack(a[::-1])for key,a in zip(['distance','inherited','angular','gram'],zip(*records))},
       err=err[::-1],end=top[::-1],name=names[::-1],D=arr(cat(D)).reshape(n,4,-1))
    s.log('max VJP error %.4g'%np.max(err),99)
if __name__=='__main__':launch(run)

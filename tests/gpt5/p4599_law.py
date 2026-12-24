"""Natural bilinear accounting and six-block free midpoint rollouts."""
from p4599_gpu import *
sources=['prefix','earlierName','self','earlierQuery']
components=['P_'+s for s in sources]+['V_'+s for s in sources]+['gate','up']
lawarms=['original','null','linear','carrier','coupled','freeLinear','freeCoupled']
def half(x):return .5*(x[::2]-x[1::2])
def mid(x):return .5*(x[::2]+x[1::2])
def stack(c,d):return t.stack([c+d,c-d],1).flatten(0,1)
def prepare():
    dr=valid99('test1')
    p=initial82('law1');q=jsonread(dr.parent/'offline_plan.json')
    need(p['snapshot']==q['snapshot'] and p['choices']==q['choices'],'identity')
    p.update(phase=4599,parent=prior99,seed=4599,code=q['code'].copy(),design=q['design'].copy())
    p['code']['p4599_law.py']=sha(Path(__file__))
    p['design']['extra']={k:sha(D/k)for k in ['test1/local/index.json','tangent.md','account.md']}
    b.gpu.__globals__['D']=D;b.gpu(p,law)
def rms(c,d,layer,correct):
    denom=c.square().mean(-1,True)+layer.variance_epsilon
    if correct:denom=denom+d.square().mean(-1,True)
    w=layer.weight*t.rsqrt(denom)
    return w*c,w*(d-c*((c*d).mean(-1,True)/denom))
def simulate(r,L,C,D0,mode):
    a=L.self_attn;m=L.mlp
    fix=mode=='coupled'
    c,d=rms(C,D0,L.input_layernorm,fix)
    def proj(W,n):
        return tuple(W(x).view(len(x),r.W,n,128).transpose(1,2)for x in [c,d])
    Q,dQ=rms(*proj(a.q_proj,40),a.q_norm,fix)
    K,dK=rms(*proj(a.k_proj,8),a.k_norm,fix)
    Q,K=r.net.rotate(Q,K,*r.angle);dQ,dK=r.net.rotate(dQ,dK,*r.angle)
    V,dV=proj(a.v_proj,8)
    K,dK,V,dV=[z.repeat_interleave(5,1)for z in (K,dK,V,dV)]
    def product(x,y):return (x@y.transpose(-1,-2))*(128**-.5)
    logits=product(Q,K)
    if fix:logits+=product(dQ,dK)
    P0=logits.masked_fill_(~r.mask,-t.inf).softmax(-1)
    y=P0@V;dy=P0@dV
    if mode!='carrier':
        dA=product(dQ,K)+product(Q,dK)
        dP=P0*(dA-(dA*P0).sum(-1,keepdim=True))
        dy+=dP@V
        if fix:y+=dP@dV
    def out(z):return a.o_proj(z.transpose(1,2).reshape_as(C))
    h=C+out(y);dh=D0+out(dy)
    z,dz=rms(h,dh,L.post_attention_layernorm,fix)
    g=m.gate_proj(z);s=t.sigmoid(g);gate=s*g;u=m.up_proj(z);du=m.up_proj(dz)
    yy=gate*u;dd=gate*du
    if mode!='carrier':
        dg=(s+g*s*(1-s))*m.gate_proj(dz)
        dd+=dg*u
        if fix:yy+=dg*du
    return h+m.down_proj(yy),dh+m.down_proj(dd)
def decompose(r,L,X,sl):
    q,k,v=r.qkv(L,X,r.angle)
    v=v.repeat_interleave(5,1);k=k.repeat_interleave(5,1)
    p0=((q@k.transpose(-1,-2))*128**-.5).masked_fill_(~r.mask,-t.inf).softmax(-1)
    def out(x):return L.self_attn.o_proj(x.transpose(1,2).reshape(len(x),r.W,5120))
    h=X+out(p0@v);m=L.mlp
    z=L.post_attention_layernorm(h);g=m.act_fn(m.gate_proj(z));u=m.up_proj(z)
    terms=[]
    earlier=r.prior
    masks=[(r.pos<5)[:,None,:]&earlier,r.name[sl][::2,None,:]&earlier,
           (r.mask&~earlier),r.question[sl][::2,None,:]&earlier]
    for weights,values in [(half(p0),mid(v)),(mid(p0),half(v))]:
        for mask in masks:terms.append(out((weights*mask[:,None])@values))
    terms.extend([m.down_proj(half(g)*mid(u)),m.down_proj(mid(g)*half(u))])
    return t.stack(terms,1)
@t.inference_mode()
def law(p,d):
    r=Run99(p,d);x=r.x;dr=D/'test1/local';r.log('begin',0,42)
    for l in range(8):
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),x)
        r.log('B'+str(l),l+1,42)
    def compare(x,k):
        return max(float(abs(cpu(x[mask])-np.load(dr/(s+str(k)+'.npy'))).max())for mask,s in [(r.name,'n'),(r.question,'q')])
    errs={'8':compare(x,8)};need(errs['8']<.0005,'input')
    d8=half(x)
    traj={k:[mid(x),d8.clone()]for k in lawarms[2:5]}
    goal=t.zeros_like(x)
    for mask,s in [(r.name,'n'),(r.question,'q')]:goal[mask]=ten98(np.load(dr/(s+'14.npy')))
    target=half(goal)-d8;del goal
    masks=[r.name[::2],r.question[::2]]
    U=ten98(np.load(D97/'grad1/local/basis.npz')['active'][:,:64].copy())
    def reduce(v,mask):return (v*mask).sum(-1)/mask.sum(-1)
    den=t.stack([t.stack([reduce(u.square().sum(-1),mask)for mask in masks],-1)for u in [target,target@U]],-1)
    dot=t.empty((6,len(d8),10,2,2),device='cuda');total=t.zeros_like(target)
    amp=.001
    fd=stack(mid(x[:16]),amp*d8[:8])
    for l in range(8,14):
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            for j in range(0,len(x),16):
                sl=slice(j,min(j+16,len(x)));s=slice(j//2,sl.stop//2)
                terms=decompose(r,L,x[sl],sl)
                total[s]+=terms.sum(1)
                for aa,(y,tgt) in enumerate([(terms,target[s]),(terms@U,target[s]@U)]):
                    raw0=(y*tgt[:,None]).sum(-1)
                    for bb,mask in enumerate(masks):dot[l-8,s,:,bb,aa]=reduce(raw0,mask[s,None])
                del terms
                for mode,(C,D0)in traj.items():
                    c1,d1=simulate(r,L,C[s],D0[s],mode)
                    C[s]=c1;D0[s]=d1
            r.step(L,x);r.step(L,fd)
        r.log('B'+str(l),l+1,42)
    errs['14']=compare(x,14)
    diff=(total-target)[r.valid[::2]]
    errs['identity']=float(diff.abs().max())
    errs['rms']=float(diff.norm()/target.norm())
    s=r.valid[:16:2]
    estimate=traj['linear'][1][:8][s]
    errs['fd']=float((half(fd)[s]/amp-estimate).norm()/estimate.norm())
    print('numerical',errs,flush=True)
    need(max(errs[k]for k in ['14','identity','rms'])<.0005,'identity')
    np.savez(d/'decomposition.npz',labels=components,dot=cpu(dot),den=cpu(den))
    save(d/'numerical.json',errs)
    need(errs['fd']<.03,'tangent')
    B=mid(x)
    fields=[x,stack(B,d8)]+[stack(B,traj[k][1])for k in lawarms[2:5]]+[stack(*traj[k])for k in ['linear','coupled']]
    errors={}
    for name,w in zip(lawarms,fields):
        e=half(w)-half(x);ce=mid(w)-B
        errors[name]=cpu(t.stack([t.stack([reduce(v.square().sum(-1),mask)for mask in masks],1)for v in [e,e@U,ce,ce@U]],-1))
    np.savez(d/'fieldError.npz',**errors)
    data=cat(fields);del fields,traj,d8,total,B
    t.cuda.empty_cache()
    for l in range(14,40):
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),data)
        r.log('suffix B'+str(l),l+1,42)
    raw0=cpu(r.scores(data[t.arange(len(data),device='cuda'),r.end.repeat(len(lawarms))+6])).reshape(len(lawarms),-1,2,11)
    ref=np.load(dr/'readout.npz')
    chk=max(float(abs(raw0[0]-ref['nat40']).max()),float(abs(raw0[1]-ref['y40'][arms.index('avgBoth')]).max()))
    need(chk<.0005 and np.isfinite(raw0).all(),'scoring')
    np.savez(d/'output.npz',arms=lawarms,y=raw0,replay=chk)
    print('replay',chk,flush=True);r.log('done',42,42)
if __name__=='__main__':prepare()

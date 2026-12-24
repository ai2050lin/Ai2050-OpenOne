"""Exploratory switches on the approximate six-step generator, not on the actual network."""
from p4599_law import *
def factor(r,L,C,D0,mode):
    a=L.self_attn;m=L.mlp
    fix=bool(mode&1)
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
    if mode&2:logits+=product(dQ,dK)
    P0=logits.masked_fill_(~r.mask,-t.inf).softmax(-1)
    y=P0@V;dy=P0@dV
    dA=product(dQ,K)+product(Q,dK)
    dP=P0*(dA-(dA*P0).sum(-1,keepdim=True))
    dy+=dP@V
    if mode&4:y+=dP@dV
    def out(z):return a.o_proj(z.transpose(1,2).reshape_as(C))
    h=C+out(y);dh=D0+out(dy)
    z,dz=rms(h,dh,L.post_attention_layernorm,fix)
    g=m.gate_proj(z);s=t.sigmoid(g);gate=s*g;u=m.up_proj(z);du=m.up_proj(dz)
    yy=gate*u;dd=gate*du
    dg=(s+g*s*(1-s))*m.gate_proj(dz)
    dd+=dg*u
    if mode&8:yy+=dg*du
    return h+m.down_proj(yy),dh+m.down_proj(dd)

@t.inference_mode()
def runfactor(p,d):
    r=Run99(p,d);r.log('input',0,8)
    def field(l):
        x=t.zeros_like(r.x)
        for mask,s in [(r.name,'n'),(r.question,'q')]:
            x[mask]=ten98(np.load(D/f'test1/local/{s}{l}.npy'))
        return x
    # Prefix states are needed even though their pair difference is zero.
    x=r.x
    for l in range(8):
        with r.net.block(l) as L:r.step(L.float().requires_grad_(False),x)
    need(float((x-field(8))[r.valid].abs().max())<.0005,'hs8')
    r.log('ready',1,8)
    Y=field(14);target=half(Y);center14=mid(Y)
    masks=[r.name[::2],r.question[::2]]
    need(x.numel()*x.element_size()*16<t.cuda.mem_get_info()[0]-4*2**30,'capacity')
    c=mid(x).repeat(16,1,1,1);v=half(x).repeat(16,1,1,1)
    for l in range(8,14):
        with r.net.block(l) as L:
            L.float().requires_grad_(False)
            for k in range(16):
                for j in range(0,len(target),24):
                    s=slice(j,j+24)
                    c[k,s],v[k,s]=factor(r,L,c[k,s],v[k,s],k)
        r.log(f'B{l}',l-6,8)
    def err(z):
        e=z.square().sum(-1)
        return t.stack([(e*m).sum(-1)/m.sum(-1)for m in masks],-1)
    E=cpu(t.stack([err(v[k]-target) for k in range(16)]))
    C=cpu(t.stack([err(c[k]-center14) for k in range(16)]))
    z=np.load(D/'law1/local/fieldError.npz')
    checks=[float(np.max(abs(u[k]-z[key][:,:,i]).sum(0)/z[key][:,:,i].sum(0))) for k,key in [(0,'freeLinear'),(15,'freeCoupled')]for i,u in [(0,E),(2,C)]]
    print(checks,flush=True)
    need(max(checks)<.0005 and np.isfinite(E).all() and np.isfinite(C).all(),'replay')
    np.savez(d/'terms.npz',errors=E,common=C,checks=checks)
    r.log('complete',8,8)
def begin():
    dr=valid99('law1');p=initial82('factor1')
    q=jsonread(dr.parent/'offline_plan.json')
    need(p['snapshot']==q['snapshot'] and p['choices']==q['choices'],'identity')
    p.update(phase=4599,parent=prior99,seed=4599,code=q['code'].copy(),design=q['design'].copy())
    p['code']['p4599_factor.py']=sha(Path(__file__))
    p['design']['extra'].update({k:sha(D/k)for k in ['law1/local/index.json','factor.md']})
    b.gpu.__globals__['D']=D;b.gpu(p,runfactor)
if __name__=='__main__':begin()

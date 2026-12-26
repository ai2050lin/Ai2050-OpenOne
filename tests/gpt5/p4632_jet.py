"""Propagate separate quadratic coefficients by source through the six blocks."""
from p4632_base import *
from transformers.models.qwen3.modeling_qwen3 import rotate_half
src=['rms','softmax','gate_up','silu','qk','pv']
def prod(x,y,j,op):
    a,u=x[:2];b,v=y[:2]
    z=op(x,y[0])+op(x[0],y)
    z[0]*=.5
    z[2+j]+=op(u,v)
    return z
def norm(x,l):
    c,d=x[:2]
    r=(c.square().mean(-1,keepdim=True)+l.variance_epsilon).reciprocal()
    s0=r.sqrt()*l.weight
    # push each incoming first/second coefficient through J
    a=(x[1:]*c).mean(-1,keepdim=True)*r
    z=x*s0
    z[1:]-=a*z[0].clone()
    z[2]+=s0*((1.5*a[0].square()-.5*r*d.square().mean(-1,keepdim=True))*c-a[0]*d)
    return z
def advance(x,l,split=True):
    def which(i):return i if split else 0
    a=l.self_attn;m=l.mlp
    n=norm(x,l.input_layernorm)
    def proj(w):return w(n).view(*n.shape[:-1],-1,a.head_dim).transpose(-2,-3)
    def rot(q):
        c,b=[v[:,:x.shape[-2]]for v in s.rot]
        return q*c+rotate_half(q)*b
    q=rot(norm(proj(a.q_proj),a.q_norm))
    k=rot(norm(proj(a.k_proj),a.k_norm)).repeat_interleave(a.num_key_value_groups,-3)
    v=proj(a.v_proj).repeat_interleave(a.num_key_value_groups,-3)
    logits=prod(q,k,which(4),lambda x,y:(x@y.transpose(-1,-2))*a.scaling)
    del q,k
    ban=t.ones(logits.shape[-2:],device=x.device,dtype=t.bool).triu(1)
    p=logits[0].masked_fill(ban,-t.inf).softmax(-1)
    dev=logits[1:]-(p*logits[1:]).sum(-1,keepdim=True)
    dp=p*dev
    u=dev[0].square()
    dp[1+which(1)]+=.5*p*(u-(u*p).sum(-1,keepdim=True))
    z=prod(t.cat([p[None],dp]),v,which(5),t.matmul)
    h=x+a.o_proj(z.transpose(-2,-3).reshape_as(x))
    r=norm(h,l.post_attention_layernorm)
    g=m.gate_proj(r);u=m.up_proj(r)
    b=g[0].sigmoid();e=b*(1-b)
    y=g*(b+e*g[0])
    y[0]=b*g[0]
    y[2+which(3)]+=.5*e*(2+g[0]*(1-2*b))*g[1].square()
    return h+m.down_proj(prod(y,u,which(2),t.mul))
def panel():
    source=read(B/'design.json');pick=[]
    for i,r in enumerate(source['rows']):
        p=source['pairs'][r['pair']]
        if r['pre']or r['side'] or (p['panel'],r['k'])not in [('dual',0),('protect',0),('order',2),('type',3)]:continue
        pick.append(dict(i=i,group=p['group'],panel=p['panel'],form=r['form'],n=len(r['ids'])-8))
    assert len(pick)==143
    return source,pick
def cd(x):
    return (x[0]+x[1])*.5,(x[0]-x[1])*.5
def both(c,d):return t.stack([c+d,c-d])
@t.no_grad()
def run():
    d,pp=panel();n=len(pp);ix=[j for p in pp for j in (p['i'],p['i']+1)]
    assert ix==sorted(ix)
    write(s.out/'pick.json',pp)
    x,last=engine.inputs([d['rows'][j]['ids'] for j in ix]+[[0]*28]);x=x[:-1]
    for j in range(8):s.fwd(x,j,32)
    c,d0=cd(x[:,:20].unflatten(0,(-1,2)).transpose(0,1))
    del x
    mask=t.arange(20,device=c.device)[None,:]<t.tensor([p['n'] for p in pp],device=c.device)[:,None]
    mask=mask&(t.arange(20,device=c.device)[None,:]>=9)
    # no name or tail differences outside visible prefix affect scored positions
    jet=t.stack([c,d0]+[t.zeros_like(c)]*6)
    doses=[.125,.5,1.]
    exact=t.stack([both(c,d0*r)for r in doses]);shadow=exact[-1].clone()
    local=t.stack([c,d0,t.zeros_like(c)])
    ctrl=c.clone()
    records=[];err=[]
    for j in range(8,14):
        with s.layers(j)as blocks:
            l=blocks[0]
            def step(x):
                for sub in x.flatten(0,-3).split(32):sub.copy_(s.block(l,sub))
            step(exact);step(shadow);step(ctrl)
            dd=cd(shadow)[1]
            shadow.copy_(both(ctrl,dd))
            for i in range(0,n,6):
                z=slice(i,i+6)
                jet[:,z]=advance(jet[:,z],l)
                w=advance(local[:,z],l,False)
                local[0,z]=w[0]+w[2];local[1,z]=w[1]
            err.append(float(((ctrl-jet[0])*mask[...,None]).abs().max()))
            def dot(x,y):return (x*y*mask[...,None]).sum((-2,-1))
            def ss(x):return dot(x,x)
            by=[]
            for e,r in zip(exact,doses):
                cc,dd=cd(e)
                true=cc-ctrl;pred=jet[2:].sum(0)*r*r
                line=[ss(true),ss(true-pred),ss(dd),ss(dd-jet[1]*r),ss(cc-local[0]),ss(dd-local[1]),ss(dd-cd(shadow)[1])]
                terms=jet[2:]*r*r
                for term in terms:line.extend([ss(term),dot(term,true),ss(true-pred+term)])
                by.append(t.stack(line,-1).cpu().numpy())
            records.append(by)
            s.log('jet B'+str(j),10+14*(j-8))
    c,d0=cd(exact[-1])
    shadowdiff=cd(shadow)[1]
    states=t.stack([both(c,d0),both(ctrl,d0),both(c,shadowdiff),shadow,both(ctrl,d0*0),both(c,d0*0),both(jet[0],jet[1]),both(jet[0]+jet[2:].sum(0),jet[1]),both(*local[:2])])
    states=states.transpose(1,2).flatten(1,2).cpu().numpy()
    ref=np.load(B/'early1/n0.npy',mmap_mode='r')[ix,:20]
    m=mask.repeat_interleave(2,0).cpu().numpy()
    replay=float(abs(states[0]-ref)[m].max())
    print('native',replay,'ctrl',err)
    assert np.isfinite(states).all() and np.isfinite(records).all() and max(err+[replay])<.01
    np.save(s.out/'moment.npy',np.array(records))
    np.save(s.out/'states.npy',states)
    write(s.out/'meta.json',dict(ix=ix,layers=list(range(8,14)),doses=doses,source=src,err=err,replay=replay,arms=['native','noC','noFeedback','clamped','center','noD','first','second','local']))
if __name__=='__main__':launch32(run)

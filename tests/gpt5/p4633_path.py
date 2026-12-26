from p4633_base import *
def jvp(x,l):
    a=l.self_attn;m=l.mlp
    def rn(x,b):
        c,d=x
        r=(c.square().mean(-1,keepdim=True)+b.variance_epsilon).reciprocal()
        return t.stack([c,d-c*((c*d).mean(-1,keepdim=True)*r)])*(r.sqrt()*b.weight)
    n=rn(x,l.input_layernorm)
    def proj(w):return w(n).view(*n.shape[:-1],-1,a.head_dim).transpose(-2,-3)
    def rot(q):
        c,b=[v[:,:x.shape[-2]]for v in s.rot]
        return q*c+rotate_half(q)*b
    q,dq=rot(rn(proj(a.q_proj),a.q_norm))
    k,dk=rot(rn(proj(a.k_proj),a.k_norm)).repeat_interleave(a.num_key_value_groups,-3)
    v,dv=proj(a.v_proj).repeat_interleave(a.num_key_value_groups,-3)
    logits=(q@k.transpose(-2,-1))*a.scaling
    dl=(dq@k.transpose(-2,-1)+q@dk.transpose(-2,-1))*a.scaling
    p=logits.masked_fill(t.ones(logits.shape[-2:],device=x.device,dtype=t.bool).triu(1),-t.inf).softmax(-1)
    dp=p*(dl-(p*dl).sum(-1,keepdim=True))
    z=t.stack([p@v,dp@v+p@dv])
    h=x+a.o_proj(z.transpose(-2,-3).reshape_as(x))
    r=rn(h,l.post_attention_layernorm)
    g,dg=m.gate_proj(r);u,du=m.up_proj(r)
    b=g.sigmoid()
    return h+m.down_proj(t.stack([b*g*u,b*g*du+b*(1+g*(1-b))*dg*u]))
def tick():
    t.cuda.synchronize();return time.perf_counter()
def predict(x,mask):
    c,d=cd(x.unflatten(0,(-1,2)).transpose(0,1))
    def mag(a):return (a*mask[...,None]).flatten(1).norm(dim=-1)
    ratio=mag(d)/mag(c)
    upper=ratio>ratio.median()
    nodes=[];weights=[]
    for k in (2,3):
        a,b=np.polynomial.legendre.leggauss(k)
        nodes.extend(((a+1)/2).tolist());weights.extend((b/2).tolist())
    nodes.append(.875)
    def make(r):
        return t.stack([both(c,d*r),t.stack([d,d])]).flatten(1,2)
    jets=[make(r)for r in nodes]
    ctr=c.clone()
    ref=x.clone()
    times=np.zeros((6,8))
    for j in range(8,14):
        with s.layers(j)as ls:
            l=ls[0]
            # Accumulated baseline and predictions live in disjoint buffers.
            clock=tick()
            for v in ref.split(32):v.copy_(s.block(l,v))
            times[j-8,0]=tick()-clock
            clock=tick()
            for v in ctr.split(32):v.copy_(s.block(l,v))
            times[j-8,1]=tick()-clock
            for k,y in enumerate(jets):
                clock=tick()
                for v in y.split(18,dim=1):v.copy_(jvp(v,l))
                times[j-8,2+k]=tick()-clock
        s.log('integration B'+str(j),15+12*(j-8))
    def solve(ix):
        z=sum(weights[i]*jets[i][1]for i in ix).unflatten(0,(2,-1))
        return t.stack([ctr+z[0],ctr-z[1]])
    a,b=solve(range(2)),solve(range(2,5))
    mid,dir0=jets[-1].unflatten(1,(2,-1))
    end=mid+.125*t.stack([dir0[0],-dir0[1]])
    pred=t.stack([a,b,t.where(upper[None,:,None,None],b,a),mid,end])
    return pred.transpose(1,2).flatten(1,2),ctr,ratio,times,ref
@t.no_grad()
def run():
    d,pp=panel();ix=[j for p in pp for j in (p['i'],p['i']+1)]
    x,last=engine.inputs([d['rows'][i]['ids']for i in ix]+[[0]*28]);x=x[:-1];last=last[:-1]
    for i in range(8):s.fwd(x,i,32)
    mask=masks(last)[0][:,:20]
    pred,ctr,ratio,times,ref=predict(x[:,:20].contiguous(),mask[::2])
    for name,y in [('pred',pred),('center',ctr),('ratio',ratio)]:np.save(s.out/(name+'.npy'),y.cpu().numpy())
    write(s.out/'lock.json',dict(ix=ix,times=times.tolist(),pred=sha(s.out/'pred.npy'),arms=['GL2','GL3','mix','inner','endpoint']))
    err=float((ref-t.from_numpy(np.load(B/'early1/n0.npy',mmap_mode='r')[ix,:20]).cuda())[mask].abs().max())
    print('times',times.sum(0),'err',err);assert err<.002 and t.isfinite(pred).all()
    write(s.out/'check.json',dict(error=err))
if __name__=='__main__':launch(run)

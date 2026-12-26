from p4633_base import *
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
def change(l,x,start,stop,arm):
    # stop is first suffix position, last valid name position is stop-1
    m=l.self_attn;ml=l.mlp
    row=t.arange(len(x),device=x.device)[:,None]
    j=t.arange(11,device=x.device)[None,:]
    pos=(stop[:,None]-1-j)%s.W
    mask=j<t.minimum(stop[::2]-start[::2],stop[1::2]-start[1::2])[:,None]
    def subtract(y,d):
        if arm&4:d=d.roll(17,dims=-1)
        d=d*mask.view(*mask.shape,*([1]*(d.ndim-2)))
        y[row,pos]=y[row,pos]-d.repeat_interleave(2,0)
        return y
    def norm(x,n):
        y=n(x)
        if not arm&2:return y
        z=y[row,pos];v=x[row,pos]
        return subtract(y,.5*(z[::2]+z[1::2])-n(.5*(v[::2]+v[1::2])))
    b=norm(x,l.input_layernorm)
    def proj(w):return w(b).view(len(x),s.W,-1,m.head_dim)
    q=norm(proj(m.q_proj),m.q_norm).transpose(1,2)
    k=norm(proj(m.k_proj),m.k_norm).transpose(1,2)
    q,k=apply_rotary_pos_emb(q,k,*s.rot)
    def rep(a):return a.repeat_interleave(m.num_key_value_groups,1)
    v=rep(proj(m.v_proj).transpose(1,2))
    a=t.nn.functional.scaled_dot_product_attention(q,rep(k),v,is_causal=True,scale=m.scaling)
    h=x+m.o_proj(a.transpose(1,2).reshape_as(x))
    z=norm(h,l.post_attention_layernorm)
    g=ml.act_fn(ml.gate_proj(z));u=ml.up_proj(z)
    y=g*u
    if arm&1:
        ga=g[row,pos];ua=u[row,pos]
        y=subtract(y,.25*(ga[::2]-ga[1::2])*(ua[::2]-ua[1::2]))
    return h+ml.down_proj(y)
def cross(x,start,stop):
    arms=[0,1,2,3,5,6,7]
    z=x.repeat(len(arms),1,1,1)
    ref=x.clone();err=[]
    for j in range(8,14):
        with s.layers(j)as ls:
            for h in ref.split(32):h.copy_(s.block(ls[0],h))
            for b,arm in enumerate(arms):
                for i in range(0,len(x),28):
                    ix=slice(i,i+28)
                    z[b,ix]=change(ls[0],z[b,ix],start[ix],stop[ix],arm)
        err.append(float((z[0]-ref).abs().max()))
        s.log('cross B'+str(j),8+5*(j-8))
    rng=t.arange(s.W,device=x.device)[None,:]
    mask=((rng>=start[:,None])&(rng<stop[:,None]))[:,:,None]
    z=t.where(mask,z,ref)
    return z,ref,mask,err
@t.no_grad()
def run():
    d,pp=panel();ix=read(valid33('path1')/'lock.json')['ix']
    x,last=engine.inputs([d['rows'][i]['ids'] for i in ix]+[[0]*28])
    x=x[:-1];last=last[:-1]
    for j in range(8):s.fwd(x,j,32)
    z,ref,mask,err=cross(x,t.full_like(last,9),last-7)
    rebuilt=z[3]+(ref-z[3])
    z=t.cat([z,rebuilt[None]])
    # keep joint effects at name boundaries for an independent closure check
    c=.5*(z[:,::2]+z[:,1::2]);h=.5*(z[:,::2]-z[:,1::2])
    def mag(v):return (v*mask[::2]).square().sum((-1,-2))
    np.save(s.out/'state.npy',t.stack([mag(w-w[0])for w in (c,h)]+[mag(w[0]-w[1]-w[2]+w[3])[None].expand(8,-1)for w in (c,h)]).cpu().numpy())
    del c,h,x
    for j in range(14,40):
        s.fwd(z.flatten(0,1),j,40)
        s.log('joint B'+str(j),36+int((j-13)*2.4))
    y=t.stack([s.score(v,last)for v in z]).cpu().numpy()
    e=float(abs(y[[0,-1]]-np.load(D/'tail1/scores.npy')[-1]).max())
    print('audit',e,err)
    assert e<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(replay=e,raw=err,ix=ix,arms=['natural','G','R','GR','shG','shR','shGR','restore']))
if __name__=='__main__':launch(run)

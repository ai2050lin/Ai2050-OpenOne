from p4631_predict import *
def mapvec(v,l,r):
    # average the donor as a step function on [0,1] over the recipient intervals
    pos=t.arange(11,device=v.device)[None,:]
    a=pos/l[:,None];b=(pos+1)/l[:,None]
    c=pos/r[:,None];d=(pos+1)/r[:,None]
    w=(t.minimum(b[:,:,None],d[:,None])-t.maximum(a[:,:,None],c[:,None])).clamp_min(0)*l[:,None,None]
    return w@v
def aligned(src,last,nq):
    clean,dmg=src
    n=len(last)//2;device=last.device
    length=last[::2]-16
    assert (length>0).all()
    m=t.arange(11,device=device)[None,:]<length[:,None]
    diff=clean[:,9:20]-dmg[:,9:20]
    v=.5*(diff[::2]-diff[1::2])*m[:,:,None]
    idx=t.arange(n,device=device).view(-1,2,nq).flip(1)
    mate=idx.flatten();wrong=idx.roll(1,dims=0).flatten()
    def donor(ind):return mapvec(v[ind],length,length[ind])
    def add(z):
        z=z*m[:,:,None]
        scale=v.norm(dim=(1,2))/z.norm(dim=(1,2)).clamp_min(1e-12)
        u=dmg.clone()
        u[:,9:20]+=t.stack([z,-z],1).flatten(0,1)*scale.repeat_interleave(2)[:,None,None]
        return u
    z=donor(mate)
    return t.stack([dmg+(clean-dmg),dmg,add(v),add(z),add(-z),add(donor(wrong)),add(t.randn_like(v))])
def mixed_tail(l,z0,z1,last,tail):
    m=l.self_attn
    cs,sn=[q[0]for q in s.rot]
    k0,v0=kv(m,l.input_layernorm(z0));k1,v1=kv(m,l.input_layernorm(z1))
    k=t.cat([k0,k1,k0]);v=t.cat([v1,v0,v0])
    k=applyrot(k,cs[:,None],sn[:,None])
    x=tail.flatten(0,1)
    h=l.input_layernorm(x)
    p=last.repeat(3)[:,None]+t.arange(-7,1,device=h.device)
    row=t.arange(len(x),device=h.device)[:,None]
    q=m.q_norm(m.q_proj(h).view(len(x),8,-1,m.head_dim))
    a,b=kv(m,h)
    c=cs[p][:,:,None];s0=sn[p][:,:,None]
    q=applyrot(q,c,s0)
    k[row,p]=applyrot(a,c,s0);v[row,p]=b
    def heads(u):return u.transpose(1,2).repeat_interleave(m.num_key_value_groups,1)
    w=(q.transpose(1,2)@heads(k).transpose(-1,-2))*m.scaling
    w.masked_fill_(t.arange(s.W,device=x.device)>p[:,None,:,None],-t.inf)
    out=w.softmax(-1)@heads(v)
    y=x+m.o_proj(out.transpose(1,2).reshape_as(h))
    tail.copy_((y+l.mlp(l.post_attention_layernorm(y))).view_as(tail))
@t.no_grad()
def run(d):
    test=valid('test1');ii=read(test/'audit.json')['ix']
    order=['dual','protect']
    ix=[j for tag in order for j in ii if d['pairs'][d['rows'][j]['pair']]['panel']==tag]
    src,last=earlydata(d,ix)
    boundary=len(mlpanel(d,'dual'))
    x=t.cat([aligned(src[:,:boundary],last[:boundary],6),aligned(src[:,boundary:],last[boundary:],2)],1)
    del src
    t.cuda.empty_cache()
    pos=last[:,None]+t.arange(-7,1,device=x.device)
    tail=x[1,t.arange(len(last),device=x.device)[:,None],pos].unsqueeze(0).repeat(3,1,1,1)
    for j in range(14,40):
        if j%5==0:check_write(B,3<<30)
        with s.layers(j)as ls:
            l=ls[0]
            for i in range(0,len(last),32):
                m=slice(i,i+32)
                mixed_tail(l,x[0,m],x[1,m],last[m],tail[:,m])
            for a in x.flatten(0,1).split(40):a.copy_(s.block(l,a))
        s.log('rescue B'+str(j),3+(j-14)*3)
    y=t.stack([s.score(q,last)for q in x]+[s.score(q,t.full_like(last,7))for q in tail]).cpu().numpy()
    ref=np.load(test/'y.npy')[:2,[ii.index(i)for i in ix]]
    err=[float(abs(y[:2]-ref).max()),float(abs(y[-1]-ref[0]).max())]
    print(err);assert max(err)<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(ix=ix,err=err,plan=sha(B/'rescue.md'),arms=['whole','Noff','self','alias','reverse','foreign','random','Konly','Vonly','KV']))
if __name__=='__main__':start31(run)

from p4633_joint import *
from p4633_path import jvp
def material():
    d=read(D/'pool.json')
    pairs=[q for q in read(D/'facts.json')['facts']if q['tag']=='000'and q['genus']=='Achillea']
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda u:tok.encode(u).ids
    prompts=[('Botany\n','\nThe typical flower color is'),('Field notes\n','\nBloom colour:'),('Plant details\n','\nFlower color in nature:'),('Plants:\n','\nBlossom color:'),('Plant list\n','\nPetal color:'),('Flora\n','\nThe flowers are typically')]
    rr=[]
    for form in [0,1]:
        for pair in pairs:
            if not all(len(o['name'])>form for o in pair['objects']):continue
            assert [o['target']for o in pair['objects']]==[10,9]
            for j,(u,v) in enumerate(prompts):
                for o in pair['objects']:
                    z=o['name'][form];ids=enc(u+z+v);assert ids==enc(u)+enc(z)+enc(v)
                    rr.append(dict(name=z,form=form,frame=j,group=pair['objects'][1]['source'],text=u+z+v,ids=ids,start=len(enc(u)),stop=len(enc(u+z)),gold=o['target']))
    assert len(rr)==60
    return rr
def no_read(l,x,start,stop):
    idx=t.arange(s.W,device=x.device)
    att=(idx[:,None]>=idx[None,:])[None]&~((idx[None,:,None]>=stop[:,None,None])&(idx[None,None,:]>=start[:,None,None])&(idx[None,None,:]<stop[:,None,None]))
    m=l.self_attn;b=l.input_layernorm(x)
    def proj(w):return w(b).view(len(x),s.W,-1,m.head_dim)
    def rep(z):return z.transpose(1,2).repeat_interleave(m.num_key_value_groups,1)
    q,k=apply_rotary_pos_emb(m.q_norm(proj(m.q_proj)).transpose(1,2),m.k_norm(proj(m.k_proj)).transpose(1,2),*s.rot)
    r=t.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(m.num_key_value_groups,1),rep(proj(m.v_proj)),attn_mask=att[:,None],scale=m.scaling)
    h=x+m.o_proj(r.transpose(1,2).reshape_as(x))
    return h+l.mlp(l.post_attention_layernorm(h))
def wrong(w,start,stop):
    i=t.arange(s.W,device=w.device)[None,:];n=(stop-start)[:,None]
    a=(i-start[:,None])/n;b=a+1/n
    flip=t.arange(len(w),device=w.device)^1
    mat=(t.minimum(b[:,:,None],b[flip,None,:])-t.maximum(a[:,:,None],a[flip,None,:])).clamp_min(0)
    return (mat*n[:,:,None])@w[flip]
@t.no_grad()
def run():
    rr=material();write(s.out/'inputs.json',rr)
    start,stop=[t.tensor([r[k]for r in rr],device='cuda')for k in ['start','stop']]
    x,last=engine.inputs([r['ids']for r in rr])
    for j in range(8):s.fwd(x,j,32)
    idx=t.arange(s.W,device=x.device)[None,:]
    mask=((idx>=start[:,None])&(idx<stop[:,None]))[:,:,None]
    # strictly separate name prediction from suffix and from real hs14
    v=x*mask*.5;ctr=x-v
    nodes,ww=np.polynomial.legendre.leggauss(3)
    jets=[t.stack([ctr+u*v,v])for u in list((nodes+1)/2)+[.875]]
    for j in range(8,14):
        with s.layers(j)as ls:
            for a in jets:
                for b in a.split(12,dim=1):b.copy_(jvp(b,ls[0]))
            ctr=s.block(ls[0],ctr)
    pred=ctr+sum(w*.5*a[1] for w,a in zip(ww,jets))
    y0=jets[-1][0];end=y0+.125*jets[-1][1]
    np.save(s.out/'forecast.npy',t.stack([pred,y0,end]).cpu().numpy())
    write(s.out/'lock.json',dict(forecast=sha(s.out/'forecast.npy'),method='hs8 half-name to full-name, 3 nodes or .875'))
    z,ref,mask,err=cross(x,start,stop)
    inc=(ref-x)*mask
    def match(v):
        v=v*mask
        return v*(inc.norm(dim=(1,2))/v.norm(dim=(1,2)).clamp_min(1e-10))[:,None,None]
    zero=t.where(mask,x,ref)
    foreign=match(wrong(inc,start,stop))
    rand=match(t.randn_like(inc))
    extra=[zero,zero+inc,zero+foreign,zero+rand,zero+.5*inc,ref]+[t.where(mask,h,ref)for h in (pred,y0,end)]
    z=t.cat([z,t.stack(extra)])
    names=['natural','G','R','GR','shG','shR','shGR','zero','restore','wrong','random','half','no_read','GL3','inner','end']
    for j in range(14,40):
        with s.layers(j)as ls:
            for group in (z[:12],z[13:]):
                for v in group.flatten(0,1).split(32):v.copy_(s.block(ls[0],v))
            z[12]=no_read(ls[0],z[12],start,stop)
        s.log('yarrow B'+str(j),36+int(2.4*(j-13)))
    y=t.stack([s.score(a,last)for a in z]).cpu().numpy()
    replay=float(abs(y[0]-y[8]).max());print('replay',replay)
    assert replay<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(replay=replay,arms=names,err=err))
if __name__=='__main__':launch(run)

from p4627_capture import *
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
import torch.nn.functional as F
def mainrows(d):
    return [r for r in d['rows']if not d['pairs'][r['pair']]['pilot']]
def subset(d,train):
    return [i for i,r in enumerate(mainrows(d))if 2<=r['pair']<40 and (r['pair']<16)==train and r['frame']==int(not train)]
def masks(last):
    j=t.arange(s.W,device=last.device)[None,:]
    return ((j>=9)&(j<=last[:,None]-8)),j>last[:,None]-8
def meanpair(x):
    return (x+x.unflatten(0,(-1,2)).flip(1).flatten(0,1))*.5
def remove(x,mask):
    return t.where(mask[...,None],meanpair(x),x)
def intervene(l,x,last,r):
    # One unmodified and one modified attention, sharing projections.
    z=l.input_layernorm(x)
    m=l.self_attn
    shape=(*x.shape[:2],-1,m.head_dim)
    q=m.q_norm(m.q_proj(z).view(shape)).transpose(1,2)
    k=m.k_norm(m.k_proj(z).view(shape)).transpose(1,2)
    v=m.v_proj(z).view(shape).transpose(1,2)
    q,k=apply_rotary_pos_emb(q,k,*s.rot)
    name,suffix=masks(last)
    def att(k,v):
        return F.scaled_dot_product_attention(q,k.repeat_interleave(m.num_key_value_groups,1),v.repeat_interleave(m.num_key_value_groups,1),is_causal=True,scale=m.scaling)
    def mix(k):return t.where(name[:,None,:,None],meanpair(k),k)
    a=att(k,v)
    a=t.where((suffix&r[:,None])[:,None,:,None],att(mix(k),mix(v)),a)
    y=x+m.o_proj(a.transpose(1,2).reshape(*x.shape[:2],-1))
    return y+l.mlp(l.post_attention_layernorm(y))
def patch14(x,last,train):
    n=len(last);row=t.arange(n,device=x.device)[:,None]
    j=last[:,None]+t.arange(-5,1,device=x.device)
    base=x[0];orig=base[row,j]
    delta=(orig-meanpair(orig)).view(-1,2,2,3,2,6,s.H)
    donor=delta.flip(1);rnd=t.randn_like(delta);rnd=rnd-meanpair(rnd.flatten(0,4)).view_as(delta)
    def fill(d):
        u=x[3].clone()
        d=d*(delta.norm(dim=(-2,-1),keepdim=True)/d.norm(dim=(-2,-1),keepdim=True).clamp_min(1e-10))
        u[row,j]=meanpair(u[row,j])+d.flatten(0,4)
        return u
    restore=x[3].clone();restore[row,j]=orig
    return [restore,fill(donor),fill(-donor),fill(donor.roll(1,0)),fill(rnd)]
def cutI(h14,h8,last):
    # remove only the object by flower/leaf part of the name increment
    n=len(last);name,_=masks(last)
    d=((h14-h8)*name[:,:,None]).unflatten(0,(-1,2,2,3,2))
    z=d[:,:,:,:2]
    z=z-z.mean(4,keepdim=True)
    z=z-z.mean(3,keepdim=True)
    u=h14.clone().view_as(d);u[:,:,:,:2]-=z
    return u.reshape_as(h14)
def prepare14(x,last):
    h8=x.clone()
    n=len(x)
    loc=t.arange(s.W,device=x.device)[None,:]
    masks0=[(loc>last[:,None]-k)&(loc<=last[:,None])for k in (6,8)]
    arms=[(a,b)for a in range(2) for b in range(4)]
    x=t.stack([remove(x,masks0[a])if b&1 else x for a,b in arms])
    for i in range(8,14):
        with s.layers(i)as ls:
            l=ls[0]
            for k,(a,b)in enumerate(arms):
                for off in range(0,n,40):
                    u=x[k,off:off+40]
                    if not b&2:u.copy_(s.block(l,u));continue
                    mask=masks0[a][off:off+40]
                    att=l.self_attn(l.input_layernorm(u),position_embeddings=s.rot,attention_mask=None)[0]
                    u.add_(remove(att,mask))
                    u.add_(remove(l.mlp(l.post_attention_layernorm(u)),mask))
        s.log('cross B'+str(i),9+2*(i-8))
    z=patch14(x,last,False)+[cutI(x[0],h8,last)]
    # Avoid a six-arm contiguous temporary on the larger evaluation panel.
    buf=x.new_empty((22,*x.shape[1:]))
    for k,u in enumerate([*x[:4],*x[:4],*x[4:],*x[4:],*z]):
        buf[k].copy_(u)
    return buf
@t.no_grad()
def run(d):
    train=sys.argv[3]=='fit';ix=subset(d,train)
    if not train:
        for k,v in read(U/'locked.json').items():assert sha(U/k)==v
    rr=mainrows(d)
    out=verify27('atlas1')
    ids=[rr[i]['ids']for i in ix]
    x,last=engine.inputs(ids+[[0]*28]);x=x[:-1];last=last[:-1]
    n=len(last);assert (last[::2]==last[1::2]).all()
    for i in range(8):
        s.fwd(x,i,40);s.log('early B'+str(i),i+1)
    x=prepare14(x,last)
    t.cuda.empty_cache()
    a=len(x);assert a==22
    replay=float(abs(feat(x[0],last).cpu().numpy()-np.load(out/'f14.npy',mmap_mode='r')[ix]).max())
    print('hs14 replay',replay,'N',n)
    assert replay<.002
    # Order of mask: 1 inherited, 2 writing, 4 reread, 8 all suffix
    r=t.tensor([i<16 and bool(i&4) for i in range(a)],device=x.device)
    for i in range(14,40):
        if i%4==0:check_write(U,6<<30)
        with s.layers(i)as ls:
            for k in range(a):
                for off in range(0,n,40):
                    u=x[k,off:off+40];e=last[off:off+40]
                    if (k<16 and k&4)or k==16:
                        u.copy_(intervene(ls[0],u,e,r[k].expand(len(u))))
                    else:u.copy_(s.block(ls[0],u))
        if i==19:
            # calibration or held out 4 families for gradient diagnostics
            np.save(s.out/'h20.npy',x[:8,:96].cpu().numpy())
        s.log('read B'+str(i),22+(i-14)*3)
    y=t.stack([s.score(u,last)for u in x]).cpu().numpy()
    err=[float(abs(y[0]-np.load(out/'scores.npy')[ix]).max()),float(abs(y[0]-y[16]).max()),float(abs(y[0]-y[8]).max())]
    print('audit',err)
    assert max(err)<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(ix=ix,err=err,replay=replay,design=sha(U/'arms.md'),arms=['mask'+str(i)for i in range(16)]+['self','alias','swap','foreign','random','removeI']))
if __name__=='__main__':start27(run)

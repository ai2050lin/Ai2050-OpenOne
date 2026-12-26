from p4625_base import *
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
arms=['base','P','V','Gate','Up','Attn','MLP','both','self','alias','swap','random','foreign']
def half(x):
    return ((x[::2]-x[1::2])*.5)
def signed(x):
    return t.stack((x,-x),1).flatten(0,1)
def align(rr):
    mats=[]
    for r in rr:
        for j,n in enumerate(r['lens']):
            m=r['lens'][j^1]
            a=np.zeros((28,28))
            a[:9,:9]=np.eye(9);a[9+n:16+n,9+m:16+m]=np.eye(7)
            i=np.arange(n)[:,None];k=np.arange(m)[None,:]
            a[9:9+n,9:9+m]=np.maximum(0,np.minimum((i+1)/n,(k+1)/m)-np.maximum(i/n,k/m))*n
            assert np.allclose(a[:16+n].sum(1),1)
            mats.append(a)
    return t.as_tensor(np.stack(mats),dtype=t.float32,device='cuda')
def split_attn(m,h,row,col,a,aligner):
    # Output difference half = selection half + projected content half.
    shape=(*h.shape[:2],-1,m.head_dim)
    q=m.q_norm(m.q_proj(h).view(shape)).transpose(1,2)
    k=m.k_norm(m.k_proj(h).view(shape)).transpose(1,2)
    q,k=apply_rotary_pos_emb(q,k,*s.rot)
    v=m.v_proj(h).view(shape)
    vv=aligner@v.flatten(2)[t.arange(len(h),device=h.device)^1]
    q=q.transpose(1,2)[row,col].transpose(1,2)
    score=q@k.repeat_interleave(m.num_key_value_groups,1).transpose(2,3)*m.scaling
    score.masked_fill_(t.arange(28,device=h.device)[None,None,None,:]>col[:,None,:,None],-t.inf)
    p=score.softmax(-1)
    def writeval(v0):
        out=p@v0.transpose(1,2).repeat_interleave(m.num_key_value_groups,1)
        return m.o_proj(out.transpose(1,2).flatten(2))
    own=writeval(v);cross=writeval(vv.view(shape))
    diff=half(own);turn=half(cross)
    return (diff+turn)/2,(diff-turn)/2,(own-a).abs().max()
def sample(l,x,e,mat,mode,inject):
    row=t.arange(len(x),device=x.device)[:,None];col=e[:,None]+t.arange(-5,1,device=x.device)
    h=l.input_layernorm(x)
    a=l.self_attn(h,attention_mask=None,position_embeddings=s.rot)[0]
    wa=a[row,col]
    da=half(wa)
    if mode in ['base','P','V']:
        P0,V0,err=split_attn(l.self_attn,h,row,col,wa,mat)
        if mode in ['P','V']:a[row,col]-=signed(P0 if mode=='P'else V0)
    if mode in ['Attn','both','self','alias','swap','random','foreign']:
        a[row,col]+=signed(inject[0]-da)
    z=x+a;u=l.post_attention_layernorm(z)
    g=l.mlp.act_fn(l.mlp.gate_proj(u));up=l.mlp.up_proj(u)
    b=l.mlp.down_proj(g*up)
    db=half(b[row,col])
    if mode in ['base','Gate','Up']:
        gg=g[row,col];uu=up[row,col]
        G0=l.mlp.down_proj(half(gg)*((uu[::2]+uu[1::2])/2))
        U0=l.mlp.down_proj(half(uu)*((gg[::2]+gg[1::2])/2))
        if mode in ['Gate','Up']:b[row,col]-=signed(G0 if mode=='Gate'else U0)
    if mode in ['MLP','both','self','alias','swap','random','foreign']:
        b[row,col]+=signed(inject[1]-db)
    if mode=='base':
        parts=t.stack([P0,V0,G0,U0],1)
        return z+b,t.stack([da,db]),parts,t.stack([err,(G0+U0-db).abs().max()])
    return z+b
@t.no_grad()
def run():
    d=read(Y/'design.json');rr=d['fit']+d['test'];n=len(rr)
    _,last=init(rr);del _
    mat=align(rr)
    alt=t.tensor([r['foreign']+off for tag,off in [('fit',0),('test',len(d['fit']))]for r in d[tag]],device='cuda')
    src=valid25('early1')
    x=t.from_numpy(np.load(src/'h8.npy')).cuda().unsqueeze(0).repeat(len(arms),1,1,1)
    idx=t.arange(n*4,device='cuda')[:,None];col=last[:,None]+t.arange(-5,1,device='cuda')
    trace=[];stats=[];errs=[]
    for j in range(8,14):
        check_write(Y,6<<30)
        with s.layers(j)as ls:
            inc=[];part=[];test=[]
            for m in range(0,n*4,32):
                z=slice(m,m+32)
                out,a,r,e=sample(ls[0],x[0,z],last[z],mat[z],'base',None)
                inc.append(a);part.append(r);test.append(e)
                x[0,z].copy_(out)
            increments=t.cat(inc,1);parts=t.cat(part)
            errs.append(t.stack(test).amax(0).cpu().tolist())
            assert max(errs[-1])<.002,errs
            vec=increments.view(2,n,2,6,-1)
            def scaled(u):
                return (.25*u*(vec.norm(dim=(-2,-1),keepdim=True)/u.norm(dim=(-2,-1),keepdim=True).clamp_min(1e-10))).flatten(1,2)
            donor=scaled(vec.flip(2))
            inject={'self':increments,'alias':donor,'swap':-donor,'random':scaled(t.randn_like(vec)),'foreign':scaled(vec[:,alt].flip(2))}
            blank=t.zeros_like(increments)
            for k,mode in enumerate(arms[1:],1):
                for m in range(0,n*4,32):
                    z=slice(m,m+32)
                    x[k,z].copy_(sample(ls[0],x[k,z],last[z],mat[z],mode,inject.get(mode,blank)[:,m//2:(m+32)//2]))
            # signed shares plus pairwise dot products, not independent energy fractions
            u=parts.reshape(n,2,4,-1).flatten(1,2)
            stats.append((u@u.transpose(1,2)).cpu().numpy())
            trace.append(half(x[0,idx,col]).cpu().numpy())
        s.log('B'+str(j),6+(j-7)*14)
    ref=t.from_numpy(np.load(src/'h14.npy')).cuda()
    replay=float((ref-x[0]).abs().max())
    rescue=float((x[0]-x[8]).abs().max())
    print('replay',replay,rescue,errs)
    assert replay<.002 and rescue<.002 and t.isfinite(x).all()
    np.save(s.out/'arms.npy',x.cpu().numpy())
    np.savez(s.out/'trace.npz',gram=np.stack(stats),half=np.stack(trace))
    write(s.out/'audit.json',dict(arms=arms,manual=errs,replay=replay,rescue=rescue))
if __name__=='__main__':launch(run)

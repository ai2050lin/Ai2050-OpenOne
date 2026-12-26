from p4637_base import *
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
def positions(n):
    j=t.arange(17,device=n.device)[None]
    return t.where(j<11,n[:,None]+2-j,n[:,None]+3+j-11)%22,(j<n[:,None])|(j>=11)
def attention(l,x,n):
    # query slots 0..10 by distance to name end, 11..16 by suffix order
    m=l.self_attn;u=l.input_layernorm(x);a=len(x)
    q=m.q_norm(m.q_proj(u).view(a,22,40,128)).transpose(1,2)
    k=m.k_norm(m.k_proj(u).view(a,22,8,128)).transpose(1,2)
    q,k=apply_rotary_pos_emb(q,k,*s.rot)
    p=((q@k.repeat_interleave(5,1).transpose(-1,-2))*m.scaling).masked_fill(t.ones((22,22),device=x.device,dtype=t.bool).triu(1),-t.inf).softmax(-1)
    pos,val=positions(n);b=t.arange(a,device=x.device)
    y=p.permute(0,2,3,1)[b[:,None,None],pos[:,:,None],pos[:,None,:11]]
    return (y*(val[:,:,None]&val[:,None,:11])[...,None]).transpose(2,3)
def rebuild(at,d):
    # Each group of 5 query heads shares one V head.
    return t.einsum('nqhp,ncqhd->ncphd',at,d).reshape(len(d),10,11,8,5,128).sum(-2).flatten(-2)
def run(doc):
    tr=sys.argv[3]=='train';assert tr or sys.argv[3]=='test'
    if not tr:
        for k,h in read(I/'lock.json')['files'].items():assert sha(ROOT/k)==h,k
    p=valid('early1');ii=chosen(doc['rows'],tr);rr=[doc['rows'][i]for i in ii]
    x,last=inp(rr);del x
    x=t.from_numpy(np.load(p/'hs14.npy',mmap_mode='r')[ii]).cuda()
    mask=mask35(rr);N=len(rr);n=t.tensor([o['n']for o in rr],device=x.device)
    xs=[]
    with t.no_grad():
        for j in range(14,40):
            if j>=28:xs.append(x.cpu())
            if j==28:
                np.save(s.out/'hs28.npy',xs[-1].numpy())
                z=x.clone()
                with s.layers(j)as ls:
                    l=ls[0];v=l.self_attn.v_proj(l.input_layernorm(x))
                    np.save(s.out/'P.npy',attention(l,x,n).cpu().numpy())
                    np.save(s.out/'V.npy',aligned(v,n).cpu().numpy())
                    for i in range(0,N,32):
                        r=slice(i,i+32)
                        def hook(mod,args,w):return w*(1-.75*mask[r,:,None])
                        h=l.self_attn.v_proj.register_forward_hook(hook)
                        try:z[r]=s.block(l,z[r])
                        finally:h.remove()
                        x[r]=s.block(l,x[r])
            else:
                with s.layers(j)as ls:
                    for b in ([x,z]if j>28 else [x]):
                        for w in b.split(32):w.copy_(s.block(ls[0],w))
            s.log('forward B'+str(j),2+int((j-13)*1.4))
        scores=t.stack([s.score(b,last)[:,:11]for b in [x,z]])
        np.save(s.out/'y.npy',scores.cpu().numpy());del z
    u=x[t.arange(N,device='cuda'),last].detach().requires_grad_()
    logits=s.net.model.norm(u)@s.head.T
    y=t.stack([w.logsumexp(-1) for w in logits.split(list(map(len,s.cols)),-1)[:11]],1)
    g=t.zeros((N,10,s.W,s.H),device=x.device)
    for c in range(10):
        g[t.arange(N,device=x.device),c,last]=t.autograd.grad(label(y)[:,c].sum(),u,retain_graph=c<9)[0]
    err=[float((y.detach()-scores[0]).abs().max())]
    del x
    weights=np.lib.format.open_memmap(s.out/'D.npy',mode='w+',dtype='f',shape=(N,10,17,40,128))
    stats=[]
    for j in reversed(range(28,40)):
        x=xs.pop().cuda()
        if j==28:grad=t.empty((N,10,s.W,v.size(-1)),device=x.device)
        with s.layers(j)as ls:
            l=ls[0]
            for i in range(0,N,24):
                r=slice(i,i+24);a=x[r].detach().requires_grad_()
                hold=[]
                if j==28:h=l.self_attn.v_proj.register_forward_hook(lambda m,arg,out:hold.append(out));h2=l.self_attn.o_proj.register_forward_pre_hook(lambda m,arg:hold.append(arg[0]))
                try:b=s.block(l,a)
                finally:
                    if j==28:h.remove();h2.remove()
                for c in range(10):
                    if j==28:
                        u,d=t.autograd.grad(b,hold,g[r,c],retain_graph=c<9)
                        grad[r,c].copy_(u)
                        pos,validq=positions(n[r])
                        weights[r,c]=(d[t.arange(len(d),device='cuda')[:,None],pos]*validq[...,None]).reshape(-1,17,40,128).cpu().numpy()
                    else:g[r,c].copy_(t.autograd.grad(b,a,g[r,c],retain_graph=c<9)[0])
        q0=grad if j==28 else g
        stats.append(t.stack([((q0.square().sum(-1))*m[:,None]).sum(-1).cpu()for m in [mask,~mask]],-1))
        s.log('adjoint B'+str(j),39+int((40-j)*4.9))
    print('error',err)
    assert max(err)<.002 and t.isfinite(grad).all()
    weights.flush()
    G=gradname(grad.cpu().numpy(),n.cpu().numpy())
    A=np.load(s.out/'P.npy');errG=[]
    for i in range(0,N,24):
        r=slice(i,i+24)
        q=rebuild(t.from_numpy(A[r]).cuda(),t.from_numpy(weights[r]).cuda()).cpu().numpy()
        errG.append(float(abs(q-G[r]).max()))
    assert max(errG)<.0001,max(errG)
    np.save(s.out/'grad.npy',grad.cpu().numpy())
    np.save(s.out/'norm.npy',t.stack(stats[::-1]).numpy())
    write(s.out/'audit.json',dict(ix=ii,rebuild=max(errG),err=err,cols=COL,lock=None if tr else sha(I/'lock.json')))
if __name__=='__main__':launch(run)

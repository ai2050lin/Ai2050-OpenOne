from p4636_base import *
COL=[i for i in range(11)if i!=9]
def centered_grad(z):
    m=z.sum(1,keepdims=True)/11
    return t.stack([-m[:,0]if j==9 else z[:,COL.index(j)]-m[:,0]for j in range(11)],1)
def label(y):return y[:,COL]-y[:,9,None]
def run(doc):
    tr=sys.argv[3]=='train';assert tr or sys.argv[3]=='test'
    if not tr:
        for k,h in read(H/'lock.json')['files'].items():assert sha(ROOT/k)==h,k
    p=valid36('early1');ii=chosen(doc['rows'],tr);rr=[doc['rows'][i]for i in ii]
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
    stats=[]
    for j in reversed(range(28,40)):
        x=xs.pop().cuda()
        if j==28:grad=t.empty((N,10,s.W,v.size(-1)),device=x.device)
        with s.layers(j)as ls:
            l=ls[0]
            for i in range(0,N,24):
                r=slice(i,i+24);a=x[r].detach().requires_grad_()
                hold=[]
                if j==28:h=l.self_attn.v_proj.register_forward_hook(lambda m,arg,out:hold.append(out))
                try:b=s.block(l,a)
                finally:
                    if j==28:h.remove()
                for c in range(10):
                    q=t.autograd.grad(b,hold[0]if j==28 else a,g[r,c],retain_graph=c<9)[0]
                    (grad if j==28 else g)[r,c].copy_(q)
        q0=grad if j==28 else g
        stats.append(t.stack([((q0.square().sum(-1))*m[:,None]).sum(-1).cpu()for m in [mask,~mask]],-1))
        s.log('adjoint B'+str(j),39+int((40-j)*4.9))
    print('error',err)
    assert max(err)<.002 and t.isfinite(grad).all()
    np.save(s.out/'grad.npy',grad.cpu().numpy())
    np.save(s.out/'norm.npy',t.stack(stats[::-1]).numpy())
    write(s.out/'audit.json',dict(ix=ii,err=err,cols=COL,lock=None if tr else sha(H/'lock.json')))
if __name__=='__main__':launch36(run)

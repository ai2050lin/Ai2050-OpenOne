from p4636_score import *
def run(doc):
    p=valid36('test1');ts=read(H/'lock.json')['ts']
    strata=defaultdict(list)
    for i in ts:
        a=doc['rows'][i];strata[a['n'],a['form']].append(i)
    ii=[]
    for z in strata.values():
        ix=sorted(z,key=key36)
        for a,b in zip(ix[::2],ix[1::2]):
            if doc['rows'][a]['id']!=doc['rows'][b]['id']:ii.extend([a,b])
    rr=[doc['rows'][i]for i in ii];at=[ts.index(i)for i in ii]
    N=len(rr);assert N%2==0
    x,last=inp(rr);del x
    x=t.from_numpy(np.load(p/'hs28.npy',mmap_mode='r')[at]).cuda()
    xs=[]
    with t.no_grad():
        for j in range(28,40):
            xs.append(x.cpu());s.fwd(x,j,32)
            s.log('replay '+str(j),2+int((j-27)*2))
        scores=t.from_numpy(np.load(p/'y.npy')[:,at]).cuda()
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
        if j==28:grad=t.empty((N,10,s.W,1024),device=x.device);cross=t.empty_like(grad)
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
                        d=t.autograd.grad(b,hold[1],g[r,c],retain_graph=True)[0]
                        grad[r,c]=t.autograd.grad(hold[1],hold[0],d,retain_graph=True)[0]
                        other=d.reshape(-1,2,*d.shape[1:]).flip(1).flatten(0,1)
                        cross[r,c]=t.autograd.grad(hold[1],hold[0],other,retain_graph=c<9)[0]
                    else:g[r,c].copy_(t.autograd.grad(b,a,g[r,c],retain_graph=c<9)[0])
        s.log('adjoint '+str(j),26+int((40-j)*5))
    n=np.array([o['n']for o in rr]);G,T=[gradname(w.cpu().numpy(),n)for w in (grad,cross)]
    ref=gradname(np.load(p/'grad.npy',mmap_mode='r')[at],n)
    err.append(float(abs(ref-G).max()))
    assert err[0]<.002 and err[1]<.0001,err
    V=np.load(p/'V.npy')[at]
    def diff(y):return y[::2]-y[1::2]
    def mid(y):return .5*(y[::2]+y[1::2])
    A=.5*(diff(G)+diff(T));B=diff(G)-A
    def decomposition(parts,whole):
        assert np.allclose(sum(parts),whole,atol=.0001)
        w=np.stack([whole,*parts]).reshape(len(parts)+1,N//2,-1).astype(float)
        return np.einsum('ind,jnd->nij',w,w)
    g=decomposition([gfull(A),gfull(B)],gfull(diff(G)))
    y=decomposition([deriv(A,mid(V)),deriv(B,mid(V)),deriv(mid(G),diff(V))],diff(deriv(G,V)))
    dy=diff(center((scores[1]-scores[0]).cpu().numpy()))
    q=decomposition([deriv(A,mid(V)),deriv(B,mid(V)),deriv(mid(G),diff(V)),dy-diff(deriv(G,V))],dy)
    write(s.out/'source.json',dict(err=err,idx=ii,grad=g.tolist(),linear=y.tolist(),actual=q.tolist()))
if __name__=='__main__':launch36(run)

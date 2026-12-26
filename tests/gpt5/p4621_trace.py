from p4621_base import *
def block_pull(l,u,g):
    parts={}
    def pre(m,args):parts['post']=args[0]
    def tap(name):
        def hook(m,args,out):parts[name]=out
        return hook
    hooks=[l.post_attention_layernorm.register_forward_pre_hook(pre),
           l.self_attn.k_proj.register_forward_hook(tap('k')),l.self_attn.v_proj.register_forward_hook(tap('v'))]
    try:v=s.block(l,u)
    finally:
        for h in hooks:h.remove()
    h,r,k,b=t.autograd.grad(v,(u,parts['post'],parts['k'],parts['v']),g,retain_graph=True)
    K=t.autograd.grad(parts['k'],u,k,retain_graph=True)[0]
    V=t.autograd.grad(parts['v'],u,b)[0]
    return h,t.stack([h-r-K-V,K,V,r-g],1)
def run(rr):
    d=C/'kernel1'
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    w=read(B/'capture1/audit.json')['width']
    s.W=w
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
    s.rot=rope(t.empty(1,w,s.H,device='cuda'),t.arange(w,device='cuda')[None])
    cache={};tmp=t.from_numpy(np.load(d/'h20.npy'))
    with t.no_grad():
        x=tmp.cuda()
        for j in range(20,40):
            if j%4==0:cache[j]=x.cpu()
            s.fwd(x,j,40)
            if j%2:s.log('later B'+str(j),j-18)
    last=t.tensor([len(r['ids'])-1 for r in rr[:612]],device='cuda')
    raw=s.score(x,last)
    err=float(abs(raw.cpu().numpy()-np.load(B/'capture1/base.npy')[:612]).max())
    print('replay',err);assert err<.002
    # Within each name: flower new-old, leaf same new-old, leaf top-2, order top-2.
    rank=[0,5,3,4]
    ix=t.arange(612,device='cuda').view(51,3,4)[:,[0,1,1,2]].transpose(1,2).flatten()
    lab=np.load(B/'capture1/labels.npy')[:,rank].transpose(0,2,1,3).reshape(-1,2)
    v=x[ix].detach().requires_grad_(True)
    z=s.score(v,last[ix]).gather(1,t.tensor(lab,device='cuda'))
    grad=t.autograd.grad((z[:,0]-z[:,1]).sum(),v)[0]
    del v,z,x
    rows=[rr[j] for j in ix.tolist()]
    mask=s.span(rows).unsqueeze(-1)
    true=t.from_numpy(np.load(B/'capture1/grad.npy')[:,rank].transpose(0,2,1,3,4).copy()).cuda().view_as(grad)
    ref=true*mask
    den=ref.square().sum((1,2));assert den.min()>1e-12
    refDelta=(ref[0::4]-ref[1::4]);denDelta=refDelta.square().sum((1,2));assert denDelta.min()>1e-12
    rec=t.empty((20,len(ix),4),device='cuda')
    diff=t.empty((20,len(ix)//4,4),device='cuda')
    rawEnergy=t.empty((20,len(ix),4),device='cuda')
    states=t.empty((20,len(ix)//4,4),device='cuda')
    for lo in [36,32,28,24,20]:
        with s.layers(lo,4)as ls:
            hs=[cache.pop(lo).cuda()]
            with t.no_grad():
                for l in ls[:-1]:
                    h=hs[-1].clone()
                    for batch in h.split(32):batch.copy_(s.block(l,batch))
                    hs.append(h)
            for j in range(lo+3,lo-1,-1):
                a=hs.pop()
                for start in range(0,len(ix),24):
                    sl=slice(start,start+24);st=slice(start//4,start//4+6)
                    u=a[ix[sl]].detach().requires_grad_(True)
                    dx,c=block_pull(ls[j-lo],u,grad[sl])
                    rec[j-20,sl]=(c*ref[sl,None]).sum((2,3))/den[sl,None]
                    diff[j-20,st]=((c[0::4]-c[1::4])*refDelta[st,None]).sum((2,3))/denDelta[st,None]
                    rawEnergy[j-20,sl]=(c.square()*mask[sl,None]).sum((2,3))/den[sl,None]
                    p=t.nn.functional.normalize((dx*mask[sl]).flatten(1))
                    states[j-20,st]=t.stack([(p[m::4]*p[n::4]).sum(1)for m,n in [(0,1),(0,2),(0,3),(2,3)]],1)
                    grad[sl].copy_(dx);del dx,c,p,u
                del a
                s.log('VJP B'+str(j),23+int((40-j)*3.7))
        del ls,hs,l,h,batch
        t.cuda.empty_cache()
    dxerr=float((grad-true).abs().max())
    cl=float((rec.sum((0,2))-1).abs().max());cd=float((diff.sum((0,2))-1).abs().max())
    np.savez(s.out/'trace.npz',terms=rec.view(20,51,4,4,4).cpu().numpy(),diff=diff.view(20,51,4,4).cpu().numpy(),
        energy=rawEnergy.view(20,51,4,4,4).cpu().numpy(),cos=states.view(20,51,4,4).cpu().numpy())
    write(s.out/'audit.json',dict(replay=err,grad=dxerr,close=cl,closeDiff=cd))
    print('errors',dxerr,cl,cd)
    assert max(err,cl,dxerr,cd)<.002
if __name__=='__main__':start21(run)

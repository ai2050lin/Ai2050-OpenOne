from p4618_base import *
def run(rr):
    x,last,loc=get_x(rr)
    cache={}
    with t.no_grad():
        for j in range(40):
            if j in [19,20,24,28,32,36]:cache[j]=x[:404].cpu()
            if j in [8,20]:np.save(s.out/f'h{j}.npy',x.cpu().numpy())
            s.fwd(x,j,40)
            if j%3==0:s.log('B'+str(j),1+int(j*1.4))
        y=s.score(x,last).cpu().numpy()
        assert np.isfinite(y).all()
        np.save(s.out/'scores.npy',y)
    y0=x[:404].detach().requires_grad_(True)
    raw=s.score(y0,last[:404])
    g=t.tensor([[p['new'],p['gold']]for p in orig['pairs']],device='cuda').repeat_interleave(4,0)
    diff=raw.gather(1,g)
    grad=t.autograd.grad((diff[:,0]-diff[:,1]).sum(),y0)[0]
    del raw,x,y0
    for lo in [36,32,28,24,20]:
        with s.layers(lo,4)as ls:
            tmp=cache.pop(lo)
            for i in range(0,404,20):
                sl=slice(i,i+20);u=tmp[sl].cuda().requires_grad_(True);v=u
                for l in ls:v=s.block(l,v)
                grad[sl].copy_(t.autograd.grad(v,u,grad[sl])[0])
                del u,v
        s.log('grad '+str(lo),61+(36-lo))
    w=s.W
    hh=np.load(J/'capture2/h19.npy',mmap_mode='r')
    gg=np.load(J/'capture2/grad.npy',mmap_mode='r')
    tt=t.from_numpy(np.load(J/'capture2/kernel.npy')[:,:4,:4]).cuda()
    def gram(z,v):
        return (z.flatten(0,1)@v.flatten(0,1).T).double()
    ks=[];check=[];tmp=cache.pop(19)
    with t.no_grad(),s.layers(19)as ls:
        for i in range(101):
            sl=slice(i*4,i*4+4);tr=slice(i*8,i*8+4)
            # Different padded widths: reuse block with its own rotary positions.
            ids=t.from_numpy(hh[tr].copy()).cuda()
            oldrot=s.rot
            if i==0:
                rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
                rot=rope(ids,t.arange(ids.size(1),device='cuda')[None])
            s.rot=rot;s.W=ids.size(1)
            _,a=s.tapped(ls[0],ids)
            s.rot=oldrot;s.W=w
            _,b=s.tapped(ls[0],tmp[sl].cuda())
            d=t.from_numpy(gg[tr].copy()).cuda();e=grad[sl]
            assert not e[t.arange(w,device='cuda')>last[sl,None]].count_nonzero()
            def cross(a,b,d,e):return (gram(a,b)*gram(d,e)).view(4,a.size(1),4,b.size(1)).sum((1,3))
            ks.append(cross(a,b,d,e).cpu().numpy())
            check.append(float(abs(cross(a,a,d,d)-tt[i]).max()))
            if i%20==0:s.log('cross '+str(i),80+i//6)
    np.save(s.out/'cross.npy',np.stack(ks))
    write(s.out/'check.json',dict(teacher=max(check),width=w))
    assert max(check)<.002 and np.isfinite(ks).all()
if __name__=='__main__':launch18(run)

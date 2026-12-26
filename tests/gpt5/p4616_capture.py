from p4616_base import *
def run(rr):
    x,last,loc=get_x(rr)
    assert len(x)==1414
    cache={}
    with t.no_grad():
        for j in range(40):
            if j==8:np.save(s.out/'h8.npy',x.cpu().numpy())
            if j in [19,20,24,28,32,36]:cache[j]=x.cpu()
            s.fwd(x,j,40)
            if j%3==0:s.log('forward B'+str(j),1+j)
    raw=s.score(x.requires_grad_(True),last)
    y=raw.detach().cpu().numpy().reshape(101,14,11)
    g=t.tensor([[p['new'],p['gold']]for p in orig['pairs']],device='cuda').repeat_interleave(14,0)
    diff=raw.gather(1,g)
    grad=t.autograd.grad((diff[:,0]-diff[:,1]).sum(),x)[0]
    del raw,x
    assert np.isfinite(y).all()
    np.save(s.out/'base.npy',y)
    for lo in [36,32,28,24,20]:
        with s.layers(lo,4)as ls:
            tmp=cache.pop(lo)
            for i in range(0,len(rr),18):
                sl=slice(i,i+18);u=tmp[sl].cuda().requires_grad_(True);v=u
                for l in ls:v=s.block(l,v)
                grad[sl].copy_(t.autograd.grad(v,u,grad[sl])[0])
                del u,v
            del tmp
        s.log('derivative B'+str(lo),48+(36-lo)*2)
    def gram(v):
        w=v.flatten(0,1);return w@w.T
    ks=[];tmp=cache.pop(19)
    with t.no_grad(),s.layers(19)as ls:
        for i in range(101):
            sl=slice(14*i,14*i+14)
            _,u=s.tapped(ls[0],tmp[sl].cuda())
            d=grad[sl]
            mask=t.arange(s.W,device='cuda')>last[sl,None]
            if mask.any():assert not d[mask].count_nonzero()
            a=gram(u);b=gram(d)
            k=(a.double()*b.double()).reshape(14,s.W,14,s.W).sum((1,3))
            ks.append(k.cpu().numpy())
            if i%20==0:s.log('kernel '+str(i),83+i//7)
    k=np.stack(ks);assert np.isfinite(k).all() and k.diagonal(axis1=1,axis2=2).min()>0
    np.save(s.out/'kernel.npy',k)
    write(s.out/'check.json',dict(asymmetry=float(abs(k-k.transpose(0,2,1)).max()),n=len(rr),width=s.W))
if __name__=='__main__':launch16(run)

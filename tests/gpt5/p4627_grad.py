from p4627_cause import *
def run(d):
    src=verify27('test2')
    ix=read(src/'audit.json')['ix'][:96];rr=mainrows(d)
    _,last=engine.inputs([rr[i]['ids']for i in ix]+[[0]*28]);del _
    last=last[:-1].repeat(12)
    u=t.from_numpy(np.load(src/'h20.npy')).cuda()
    x=t.cat([u,u[4:]]).flatten(0,1);del u
    flag=t.tensor([4<=j<8 for j in range(12)],device='cuda').repeat_interleave(96)
    cache={}
    def call(l,v,m):
        if m.start//96 in range(4,8):
            return intervene(l,v,last[m],flag[m])
        return s.block(l,v)
    with t.no_grad():
        for i in range(20,40):
            if i%3==2:cache[i]=x.cpu()
            with s.layers(i)as ls:
                for j in range(0,len(x),24):
                    m=slice(j,j+24)
                    x[m].copy_(call(ls[0],x[m],m))
            s.log('D forward '+str(i),2+2*(i-20))
    leaf=t.arange(len(last),device='cuda')%6>=4
    def functional(v):
        y=s.score(v,last)
        return y,t.where(leaf,y[:,11]-y[:,12],y[:,1]-y[:,9])
    x.requires_grad_(True)
    y,v=functional(x)
    yy=y.detach().cpu().numpy().reshape(12,96,-1)
    err=float(abs(yy[:8]-np.load(src/'y.npy')[:8,:96]).max())
    assert err<.002,err
    g=t.autograd.grad((v[::2]-v[1::2]).sum(),x)[0]
    del v,y,x
    for first in reversed(range(20,40,3)):
        a=cache.pop(first)
        with s.layers(first,min(3,40-first))as ls:
            for j in range(0,len(last),16):
                m=slice(j,j+16)
                orig=a[m].cuda().requires_grad_(True);z=orig
                for l in ls:z=call(l,z,m)
                g[m].copy_(t.autograd.grad(z,orig,g[m])[0])
                del z,orig
        s.log('D reverse '+str(first),44+int((38-first)*2.9))
    assert t.isfinite(g).all() and not g[t.arange(s.W,device='cuda')>last[:,None]].count_nonzero()
    # align signs within A-B before taking gradient difference
    mask,post=masks(last)
    data={}
    for name,region in [('prefix',t.arange(s.W,device='cuda')[None]<9),('name',mask),('answer',post&(t.arange(s.W,device='cuda')[None]<=last[:,None]))]:
        z=(g*region[:,:,None]).reshape(12,4,2,2,3,2,-1)
        w=z.sum(5)
        e=(w-w[:1]).square().sum(-1)
        b=w.square().sum(-1)
        data[name]=dict(relative=t.sqrt(e.sum(1)/b[:1].sum(1).clamp_min(1e-14)).cpu().tolist(),truth=b.cpu().tolist(),mse=e.cpu().tolist())
    np.save(s.out/'sensitivity.npy',g.cpu().numpy().reshape(12,96,s.W,s.H))
    np.save(s.out/'replay.npy',yy)
    write(s.out/'audit.json',dict(err=err,ix=ix,data=data))
if __name__=='__main__':start27(run)

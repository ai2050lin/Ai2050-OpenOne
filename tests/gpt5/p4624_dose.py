from p4624_capture import *
def run():
    lock=read(Z/'locked.json')
    assert lock['time']<read(s.out/'plan.json')['start'] and lock['file']==sha(Z/'forecast.npz')
    cfg=read(Z/'design.json');v=panel();ids=cfg['ids'][16:]
    n=len(ids)
    with t.no_grad():
        _,last=engine.inputs([r['ids']for r in cfg['rows']]);del _
        z=(np.array(ids)[:,None]*16+np.arange(16)).flatten()
        last=last[z]
        h=t.from_numpy(np.load(done('capture1')/'h19.npy',mmap_mode='r')[z]).cuda()
        _,x=tap(h);del h,_
        m=np.arange(len(z)).reshape(n,16)[:,12:16].flatten()
        org=x[m];end=last[m]
        a=t.arange(n*4,device='cuda')[:,None];b=end[:,None]+t.arange(-5,1,device='cuda')
        local=org[a,b].view(n,2,2,6,-1)
        mid=local.mean(2,keepdim=True);delta=(local[:,:,0]-local[:,:,1])/2
        # Match each name class as a whole, preserving the same donor signal in both directions.
        def scale(u):return u*(delta.norm(dim=(-2,-1),keepdim=True)/u.norm(dim=(-2,-1),keepdim=True))
        donor=scale(delta.flip(1))
        random=scale(t.randn_like(delta))
        other=scale(delta.flip(1).roll(1,0))
        packx=[org]
        for piece in (t.zeros_like(delta),delta,donor*.25,-donor*.25,random*.25,other*.25,donor,other):
            u=org.clone()
            u[a,b]=(mid+t.stack([piece,-piece],2)).view(n*4,6,-1)
            packx.append(u)
        assert (packx[2]-org).abs().max()<.002
        xx=t.cat(packx);del packx,x,org,u
        ends=t.cat([end,end.repeat(8)])
        labs=np.array([[1,v[i]['gold']]for i in ids])
        lab=np.tile(labs.repeat(4,0),(9,1))
        s.log('prepared '+str(len(xx)),7)
        cache=fwd(xx,True,10,1.3)
        y=s.score(xx,ends).cpu().numpy()
    grad=backward(xx,ends,np.arange(len(xx)),lab,cache,38,12)
    dd=pack(grad,ends)
    assert np.isfinite(y).all() and np.isfinite(dd).all()
    yc=y.reshape(9,n,4,13)
    dc=dd.reshape(9,n,4,15,-1)
    o=np.load(done('probe1')/'probe.npz')
    err=[float(abs(x0[0]-x0[2]).max())for x0 in [yc,dc]]
    err.extend([float(abs(yc[0]-o['y'][:,3]).max()),float(abs(dc[0]-o['grad'][:,3]).max())])
    print('replay',err);assert max(err)<.002
    np.savez(s.out/'probe.npz',ids=ids,causal=yc,dgrad=dc)
    write(s.out/'probe.json',dict(replay=err,order=['base','mid','self','true25','swap25','random25','other25','true100','other100']))
if __name__=='__main__':start24(run)

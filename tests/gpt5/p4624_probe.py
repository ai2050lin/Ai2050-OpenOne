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
        m=np.arange(len(z)).reshape(n,16)[:,:4].flatten()
        org=x[m];end=last[m]
        a=t.arange(n*4,device='cuda')[:,None];b=end[:,None]+t.arange(-5,1,device='cuda')
        local=org[a,b].view(n,2,2,6,-1)
        mid=local.mean(2,keepdim=True);delta=(local[:,:,0]-local[:,:,1])/2
        # Match each name class as a whole, preserving the same donor signal in both directions.
        def scale(u):return u*(delta.norm(dim=(-2,-1),keepdim=True)/u.norm(dim=(-2,-1),keepdim=True))
        donor=scale(delta.flip(1))
        random=scale(t.randn_like(delta))
        packx=[x]
        for piece in (t.zeros_like(delta),delta,donor,-donor,random):
            u=org.clone()
            u[a,b]=(mid+t.stack([piece,-piece],2)).view(n*4,6,-1)
            packx.append(u)
        assert (packx[2]-org).abs().max()<.002
        xx=t.cat(packx);del packx,x,org,u
        ends=t.cat([last,end.repeat(5)])
        labs=np.array([[1,v[i]['gold']]for i in ids])
        lab=np.vstack([labs.repeat(16,0),np.tile(labs.repeat(4,0),(5,1))])
        s.log('prepared '+str(len(xx)),7)
        cache=fwd(xx,True,10,1.3)
        y=s.score(xx,ends).cpu().numpy()
    grad=backward(xx,ends,np.arange(len(xx)),lab,cache,38,12)
    dd=pack(grad,ends)
    assert np.isfinite(y).all() and np.isfinite(dd).all()
    def separate(vv):
        base=vv[:n*16].reshape(n,4,4,*vv.shape[1:])
        extra=vv[n*16:].reshape(5,n,4,*vv.shape[1:])
        return base,np.concatenate([base[:,0][None],extra])
    y0,y1=separate(y);d0,d1=separate(dd)
    err=[float(abs(x0[0]-x0[2]).max())for x0 in [y1,d1]]
    print('self replay',err)
    assert max(err)<.002
    np.savez(s.out/'probe.npz',ids=ids,y=y0,grad=d0,causal=y1,dgrad=d1)
    write(s.out/'probe.json',dict(replay=err,lock=sha(Z/'locked.json'),order=['base','mid','self','true','swap','random']))
if __name__=='__main__':start24(run)

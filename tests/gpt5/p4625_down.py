from p4625_route import *
from p4624_capture import pack
def run():
    s.init_scores()
    tag=sys.argv[3];assert tag in ('fit','test')
    d=read(Y/'design.json');rr=d[tag];n=len(rr)
    lock=None
    if tag=='test':
        lock=read(Y/'lock.json')
        assert lock['time']<read(s.out/'plan.json')['start']
        assert lock['file']==sha(Y/'forecast.npz')
    with t.no_grad():
        _,last=init(rr);del _
        z=valid25('route2')
        h=np.load(z/'arms.npy',mmap_mode='r')
        q=slice(0,4*n) if tag=='fit'else slice(-4*n,None)
        u=t.from_numpy(h[:,q].copy()).cuda().flatten(0,1)
        end=last.repeat(len(arms))
        for i in range(14,20):
            s.fwd(u,i,36);s.log('B'+str(i),2+(i-13)*3)
        cache=fwd(u,True,20,.95)
        y=s.score(u,end).cpu().numpy().reshape(len(arms),n,4,-1)
        assert y.shape[-1]==11 and np.isfinite(y).all()
    g=backward(u,end,np.arange(len(u)),np.tile([1,9],(len(u),1)),cache,40,11)
    grad=pack(g,end).reshape(len(arms),n,4,15,-1)
    err=[float(abs(v[8]-v[0]).max())for v in [y,grad]]
    if tag=='fit':
        c=read(Z/'design.json')['ids'];u0=np.load(Z/'capture1/fit.npz');u1=np.load(Z/'probe1/probe.npz')
        lookup={i:(u0['d'].reshape(16,4,15,-1)[k],u0['y'].reshape(16,4,-1)[k])for k,i in enumerate(c[:16])}
        lookup.update({i:(u1['grad'][k,0],u1['y'][k,0])for k,i in enumerate(c[16:])})
        for a0,src in [(0,grad),(1,y)]:
            raw=np.stack([lookup[i][a0]for i,p in enumerate(panel())if p['gold']==9])
            if a0:raw=raw[:,:,:11]
            err.append(float(abs(raw-src[0]).max()))
    print('replay',err)
    assert max(err)<.002 and np.isfinite(grad).all()
    np.save(s.out/'d.npy',grad)
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(err=err,lock=lock,arms=arms))
if __name__=='__main__':launch(run)

"""Interchange the 11-vector at the colour group readout and propagate through an unchanged receiver."""
from p4654_cross import *
def run():
    rows,ds=start54();n=len(ds)
    rr=[rows[o['a']*12+j]for o in ds for j in range(4)]
    x,last,im=tensors(rr);mask=s.span(rr)
    bank=[]
    with t.no_grad():
        for k in range(40):
            bank.append(x.clone());s.fwd(x,k,48)
            if k%5==4:s.log('forward B'+str(k),int((k+1)*.8))
    z=s.score(x.requires_grad_(),last)
    b=t.autograd.grad(f(z,t.ones(len(rr),device=C,dtype=t.long)).sum(),z)[0]
    seed=b.reshape(n,1,4,11).expand(-1,4,-1,-1).reshape(-1,11)
    np.savez(s.out/'seed.npz',b=arr(b).reshape(n,4,11),scores=arr(z).reshape(n,4,11))
    v=x.detach().repeat_interleave(4,0).requires_grad_()
    grad=t.autograd.grad(s.score(v,last.repeat_interleave(4)),v,seed)[0]
    m=mask.repeat_interleave(4,0)
    end=last.repeat_interleave(4)
    def store(key,y):
        a=t.stack([s.pool(y,m),y[t.arange(len(m),device=C),end]],1)
        assert t.isfinite(a).all()
        np.save(s.out/(key+'.npy'),arr(a).reshape(n,4,4,2,-1))
    store('adj40',grad)
    d=[]
    for k in reversed(range(40)):
        states=bank.pop()
        with s.layers(k)as (l,):
            for i in range(0,len(rr),6):
                sl=slice(i*4,min((i+6)*4,len(grad)))
                val=states[i:i+6].repeat_interleave(4,0).requires_grad_()
                grabbed=[];hooks=[]
                if k==0:
                    for module in triple(l):hooks.append(module.register_forward_hook(lambda mod,args,output:grabbed.append(output)))
                try:y=s.block(l,val)
                finally:
                    for h in hooks:h.remove()
                out=t.autograd.grad(y,[val,*grabbed],grad[sl])
                grad[sl]=out[0]
                if k==0:d.append(t.cat(out[1:],-1))
        if k in (0,4,8,14,20,26,32,36):store('adj'+str(k),grad)
        if k%4==0:s.log('vector exchange B'+str(k),32+int((40-k)*1.6))
    D=cat(d);store('adjD',D)
    z0=D.reshape(n,4,4,s.W,-1)
    ix=t.arange(4,device=C)
    p=D54/(s.tag[0]+'2')
    ref=np.load(p/'D.npy',mmap_mode='r')[:,:4]
    diff=arr(z0[:,ix,ix])-ref
    err=float(np.linalg.norm(diff)/np.linalg.norm(ref))
    assert err<.002,err
    write(s.out/'errors.json',dict(relative=err))
    s.log('diagonal '+str(err),99)
if __name__=='__main__':launch(run)

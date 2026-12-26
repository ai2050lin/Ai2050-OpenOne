"""Terminal-seed probe. One set of 38 seeds per colour with an exact within-colour permutation control."""
from p4656_early import *
from p4656_panel import ds,match
from p4655_local import take,unitv
def measure(l,x,last,mask,base,perm):
    # First axis intact vs permuted. Shared unit input for all recipients in a row.
    seeds=t.stack([base,base[:,perm]])
    rr=t.arange(38,device=C)*4;other=rr^4
    targets=t.stack([rr,rr+1,rr+2,rr+3,other,rr+152,other+152],-1)
    takeidx=targets[None,None].expand(2,4,-1,-1).reshape(-1)
    seed=seeds[:,:,:,None].expand(-1,-1,-1,7,-1).reshape(-1,s.H)
    vals=[]
    for i in range(0,len(seed),40):
        a=slice(i,i+40);ii=takeidx[a]
        h=x[ii].requires_grad_()
        v,=t.autograd.grad(take(s.block(l,h),last[ii]),h,seed[a])
        vals.append(t.stack([take(v,last[ii])-seed[a],s.pool(v,mask[ii])]))
    z=t.cat(vals,1).reshape(2,2,4,38,7,-1)
    assert t.isfinite(z).all()and (z.norm(dim=-1)>0).all()
    u=unitv(z)
    # full workpoint Gram and change across colour seeds on the base prompt
    a=u[...,0,:].transpose(2,3)
    return arr(u@u.mT),arr(z.norm(dim=-1)),arr(a@a.mT)
def run():
    rows=begin()[360:];_,last,im=tensors(rows);mask=s.span(rows)
    p=cache('1');q=cache('2')
    x=t.tensor(np.load(p/'in7.npy')[360:],device=C)
    gold=np.array([o['gold']for o in ds])
    shift=next(k for k in range(1,38)if (gold!=np.roll(gold,k)).all())
    perm=np.roll(np.arange(38),shift)
    assert np.array_equal(np.sort(perm),np.arange(38))
    write(s.out/'design.json',dict(perm=perm.tolist(),objectives=[1,9,8,4],layers=blocks))
    bank=[]
    with t.no_grad():
        for k in range(7,40):
            bank.append(x.clone()if k in blocks else x[:152:4].clone())
            s.fwd(x,k,40)
            if k%5==4:s.log('probe fwd B%d'%k,k)
    ref=np.load(q/'y.npy')[90:]
    check=float(abs(arr(s.score(x,last)).reshape(76,4,11)-ref).max())
    assert check<.002
    lo=last[:152:4].repeat(4)
    y=x[:152:4].repeat(4,1,1).requires_grad_()
    score=s.score(y,lo)
    target=t.tensor([1,9,8,4],device=C).repeat_interleave(38)
    grad=t.autograd.grad(f(score,target).sum(),y)[0]
    for k in reversed(range(7,40)):
        b=bank.pop()
        with s.layers(k)as (l,):
            if k in blocks:
                r=take(grad,lo).reshape(4,38,-1)
                seed=t.nn.functional.normalize(r,dim=-1)
                co,length,colour=measure(l,b,last,mask,seed,perm)
                np.savez(s.out/f'probe{k}.npz',gram=co,length=length,colour=colour,base=arr(r))
                b=b[:152:4]
            if k>7:
                for i,y0 in enumerate(b.repeat(4,1,1).split(32)):
                    a=slice(i*32,(i+1)*32)
                    u=y0.detach().requires_grad_()
                    grad[a]=t.autograd.grad(s.block(l,u),u,grad[a])[0]
        if k in blocks or k%5==0:s.log('probe B%d'%k,40+int(58*(40-k)/33))
    write(s.out/'errors.json',dict(replay=check))
    s.log(str(check),99)
if __name__=='__main__':launch56(run)

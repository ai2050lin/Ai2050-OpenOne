from p4657_early import *
@t.no_grad()
def run():
    rr,m,n=begin57();z,last,im=tensors(rr);del z
    x=t.tensor(np.load(prior(1)/'in8.npy'),device=C)
    n4=4*n;ix=t.arange(n4,device=C);pair=ix^2
    span=s.span(rr)[-n4:];end=last[-n4:]
    valid=(end==end[pair])&(span==span[pair]).all(1)
    assert valid.view(2,n,2)[:,38:].all()
    pair=t.where(valid,pair,ix)
    a=x[-n4:]
    pre=t.arange(s.W,device=C)[None,:]<span.int().argmax(1)[:,None]
    e=float((a-a[pair]).abs().masked_fill(~pre[:,:,None],0).max())
    assert e<.002,e
    # For each A/B pair, native rows supply AA/BB. Mixed rows supply BA/AB.
    x=t.cat([x,t.where(span[:,:,None],a[pair],a)]);del a
    j=t.cat([last,end])
    for k in range(8,14):
        if k==13:h=select(x,j)[:,2:].clone()
        s.fwd(x,k,40);s.log('B%d'%k,(k-7)*5)
    d=select(x,j)[:,2:]-h
    np.save(s.out/'write.npy',arr(d))
    np.save(s.out/'valid.npy',arr(valid.view(2,n,2)[:,:,0]))
    x=x[-2*n4:].clone();j=j[-2*n4:]
    np.save(s.out/'in14.npy',arr(x[1:n4:2].contiguous()))
    for k in range(14,40):
        s.fwd(x,k,40)
        if k%3==0:s.log('late B%d'%k,31+int(66*(k-13)/26))
    y=arr(s.score(x,j)).reshape(2,2,n,2,11)
    ref=np.load(O56/(s.tag[0]+'2/y.npy'))[90:,:2].reshape(2,38,2,11)
    err=float(abs(y[0,:,:38]-ref).max())
    assert err<.002 and np.isfinite(y).all(),err
    np.save(s.out/'y.npy',y)
    write(s.out/'errors.json',dict(prefix=e,replay=err))
    s.log(str([e,err]),99)
if __name__=='__main__':launch57(run)

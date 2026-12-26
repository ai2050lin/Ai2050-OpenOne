from p4657_early import *
from p4657_parts import parts
@t.no_grad()
def run():
    rr,m,n=begin57()
    p=prior(2)
    diff,e=parts(s.tag,s.out)
    s.log('projected '+str(e),4)
    x,last,im=tensors(rr);del x
    orig=t.tensor(np.load(p/'in14.npy'),device=C)
    R=orig.repeat(len(diff),1,1)
    ends=last[-4*n+1::2].repeat(len(diff))
    row=t.arange(len(R),device=C)
    R[row[:,None],ends[:,None]+t.arange(-1,1,device=C)]+=t.tensor(diff,device=C).reshape(len(R),2,-1)
    del orig
    for k in range(14,40):
        s.fwd(R,k,40)
        if k%2==0:s.log('rescue B%d'%k,6+int(92*(k-13)/26))
    out=arr(s.score(R,ends)).reshape(len(diff),2,n,11)
    y=np.load(p/'y.npy')[0,:,:,1]
    replay=float(abs(out[[0,-1]]-y).max())
    assert replay<.002 and np.isfinite(out).all(),replay
    np.save(s.out/'scores.npy',out)
    write(s.out/'errors.json',dict(orthogonal=e,replay=replay))
    s.log(str(replay),99)
if __name__=='__main__':launch57(run)

from p4657_early import *
from p4657_doseplan import grid
@t.no_grad()
def run():
    for k,h in read(H57/'doseplan.json').items():assert sha(ROOT/k)==h
    rr,m,n=begin57()
    a=prior(2);b=prior(3)
    write(s.out/'extra.json',dict(seal=sha(H57/'doseplan.json'),grid=grid.tolist()))
    r=np.load(b/'components.npz')['r'].astype(float)
    D=(r-r[:,np.arange(n)^1])/2
    steps=np.stack([z*D[::-1]-D for z in grid]+[-.75*D,-D])
    x,last,_=tensors(rr);del x
    R=t.tensor(np.load(a/'in14.npy'),device=C).repeat(len(steps),1,1)
    end=last[-4*n+1::2].repeat(len(steps))
    R[t.arange(len(R),device=C)[:,None],end[:,None]+t.arange(-1,1,device=C)]+=t.tensor(steps.astype('f'),device=C).reshape(len(R),2,-1)
    for k in range(14,40):
        s.fwd(R,k,40)
        if k%4==2:s.log('dose B%d'%k,4+int((k-13)*92/26))
    y=arr(s.score(R,end)).reshape(len(steps),2,n,11)
    replay=float(abs(y[-1]-np.load(b/'scores.npy')[read(b/'spec.json').index('pairErase')]).max())
    assert replay<.002 and np.isfinite(y).all(),replay
    np.save(s.out/'scores.npy',y)
    write(s.out/'errors.json',dict(replay=replay))
    s.log(str(replay),99)
if __name__=='__main__':launch57(run)

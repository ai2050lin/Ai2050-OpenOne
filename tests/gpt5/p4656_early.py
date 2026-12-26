from p4655_cal import *
from p4656_panel import B as home,blocks,edges,O55
def launch56(fn):
    screen.Z=home;runjob(fn)
def begin():
    rows=init();p=home/'forecast.json'
    if s.out.name[1]!='1':
        for k,h in read(p).items():assert sha(ROOT/k)==h
    write(s.out/'phase.json',dict(pred=sha(p)if p.exists()else None,code={p.name:sha(p)for p in Path(__file__).parent.glob('p4656_*.py')}))
    return rows
def select(x,last):
    return x[t.arange(len(x),device=C)[:,None],last[:,None]+t.arange(-3,1,device=C)]
def cache(p):
    a=home/(s.tag[0]+p)
    for k,h in read(a/'done.json').items():assert sha(a/k)==h,k
    return a
def readout(z):
    z=arr(z).reshape(166,4,11)
    old=np.load(O55/(s.tag[0]+'1/cal.npz'))['y']
    old2=np.load(O55/(s.tag[0]+'2/scores.npy'))
    err=max(abs(z[:90,:2]-old[:,:,[i for i in range(11)]][:,[0,4]]).max(),abs(z[90:128,1:3]-old2[:,2:4]).max())
    assert np.isfinite(z).all() and err<.002,err
    np.save(s.out/'y.npy',z)
    return float(err)
@t.no_grad()
def run():
    rows=begin();x,last,im=tensors(rows);ma=s.span(rows)
    for k in range(9):
        if k in [0,4,8]:
            a=t.cat([s.pool(x,ma)[:,None,:],select(x,last)],1)
            np.save(s.out/f'h{k}.npy',arr(a).reshape(166,4,5,-1))
        if k==7:np.save(s.out/'in7.npy',arr(x))
        if k==8:break
        s.fwd(x,k,40);s.log('early B%d'%k,11*(k+1))
    err=float((x.reshape(166,4,s.W,s.H)[:,0]-x.reshape(166,4,s.W,s.H)[:,1]).abs().masked_fill((t.arange(s.W,device=C)[None,:]>=last[::4,None]-2)[:,:,None],0).max())
    assert err<.002
    write(s.out/'errors.json',dict(invisible=err))
    s.log(str(err),99)
if __name__=='__main__':launch56(run)

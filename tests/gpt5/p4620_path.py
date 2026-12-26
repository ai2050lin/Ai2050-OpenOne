from p4620_geometry import *
from p4620_capture import inputs
@t.no_grad()
def run(rr):
    d=verified('edit2')
    assert read(d/'audit.json')['lock']==sha(B/'lock.json')
    for k,h in read(B/'lock.json')['files'].items():assert sha(ROOT/k)==h
    q,last=inputs(rr,1);w=s.W;rot=s.rot
    for j in range(19):
        s.fwd(q,j,40)
        if j%3==0:s.log('prefix B'+str(j),1+j)
    files=source();weights=np.load(B/'solver.npz')['coeff'][2]
    out=t.empty((7,51,12,w,s.H),device='cuda')
    mask=s.span(rr[852:852+612])[:,:w].view(51,12,w,1)
    with s.layers(19)as ls:
        for z,i in enumerate(test):
            h,grad,_,_=fetch(z,files)
            x=F.pad(q[z*12:z*12+12],(0,0,0,s.W-w))
            y,a=s.tapped(ls[0],t.cat([h,x]))
            y=y[12:,:w];act=a[12:,:w]
            basis=a[:12,:w].reshape(3,4,w,-1)[src].flatten(0,1)
            c=t.tensor(weights[z],device='cuda',dtype=t.float32)
            delta=t.zeros(2,12*w*s.H,device='cuda')
            for off in range(0,28,4):
                sl=slice(off,off+4)
                delta.addmm_(c[:,sl],((act.flatten(0,1)@basis[sl].transpose(1,2))@grad[sl]).flatten(1))
            v=delta.view(2,12,w,s.H)
            out[0,z]=y;out[1:3,z]=y+v*mask[z];out[3:5,z]=y+v*(~mask[z]);out[5:,z]=y+v
            if z%10==0:s.log('paths '+str(i),21+z//5)
    s.W=w;s.rot=rot
    x=out.flatten(0,2)
    for j in range(20,40):
        s.fwd(x,j,44)
        s.log('path B'+str(j),32+int(3.3*(j-19)))
    y=s.score(x,last[:612].repeat(7)).view(7,51,12,13).cpu().numpy()
    np.save(s.out/'scores.npy',y)
    orig=np.load(d/'scores.npy')[[0,5,6],:,12:]
    err=float(abs(y[[0,5,6]]-orig).max())
    write(s.out/'audit.json',dict(replay=err))
    assert err<.002 and np.isfinite(y).all()
if __name__=='__main__':start20(run)

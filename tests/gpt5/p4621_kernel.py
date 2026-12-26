from p4621_base import *
from p4620_capture import inputs
@t.no_grad()
def run(rr):
    x,last=inputs(rr,1)
    for j in range(19):
        s.fwd(x,j,40)
        if j%3==0:s.log('q7 B'+str(j),1+2*j)
    np.save(s.out/'q7.npy',x[:612].cpu().numpy());del x
    d=verified('capture1')
    h=t.from_numpy(np.load(d/'h19.npy')).cuda()
    w=s.W;assert w==h.size(1)
    X=t.empty((612,w,17408),device='cuda')
    with s.layers(19)as ls:
        for j in range(0,612,32):
            sl=slice(j,j+32);u,a=s.tapped(ls[0],h[sl]);X[sl]=a;h[sl]=u
    np.save(s.out/'h20.npy',h.cpu().numpy())
    del h
    D=t.from_numpy(np.load(d/'grad.npy')).cuda().view(-1,w,5120)
    rows=np.arange(612).reshape(51,3,4)[:,src].flatten()
    xx=(X.flatten(0,1)@X.flatten(0,1).T).view(612,w,612,w).transpose(1,2).contiguous()
    xv=X.norm(dim=-1).cpu().numpy()
    del X
    t.cuda.empty_cache()
    M=t.empty(1428,1428,dtype=t.float64,device='cuda')
    idx=t.tensor(rows,device='cuda')
    for j in range(0,len(D),28):
        g=(D[j:j+28].flatten(0,1)@D.flatten(0,1).T).view(28,w,len(D),w).transpose(1,2)
        k=xx[idx[j:j+28,None],idx[None,:]]
        M[j:j+28]=(k*g).sum((2,3),dtype=t.float64)
        if j%140==0:s.log('cross '+str(j),40+j//25)
    K=M.cpu().numpy()
    same=np.stack([K[j:j+28,j:j+28] for j in range(0,len(K),28)])
    err=float(abs(same-np.load(B/'geometry1/k.npz')['K']).max())
    sym=float(abs(K-K.T).max())
    print('kernel replay',err,sym)
    np.savez(s.out/'bank.npz',K=(K+K.T)/2,norm=xv,rows=rows)
    write(s.out/'audit.json',dict(replay=err,sym=sym))
    assert max(err,sym)<.002 and np.isfinite(K).all()
if __name__=='__main__':start21(run)

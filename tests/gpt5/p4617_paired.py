"""Post-hoc: source and same-form neighbor supply one paired update, applied to its own training input and all four test prompts."""
from p4617_base import *
from p4616_roles import prep
@t.no_grad()
def run(rr):
    prep(rr);d=verified('capture2')
    last=t.tensor([len(r['ids'])-1 for r in rr],device='cuda').view(101,8)
    kernel=np.load(d/'kernel.npy');diag=np.diagonal(kernel,axis1=1,axis2=2)[:,:4].copy()
    cross=kernel[:,np.arange(4),np.arange(4)^1]
    distance=diag+diag[:,np.arange(4)^1]-2*cross
    assert distance.min()>0
    rate=2/np.sqrt(diag*distance)
    assert np.allclose(rate**2*distance,4/diag)
    h19=np.load(d/'h19.npy',mmap_mode='r')
    h20=np.load(d/'h20.npy',mmap_mode='r')
    grad=np.load(d/'grad.npy',mmap_mode='r')
    rows=np.array([[k,4,5,6,7]for k in range(4)])
    check=0.;chunks=[];norms=[];labs=[]
    with s.layers(19)as ls:
        for i in range(101):
            sl=slice(8*i,8*i+8)
            h,a=s.tapped(ls[0],t.from_numpy(h19[sl].copy()).cuda())
            check=max(check,float((h-t.from_numpy(h20[sl].copy()).cuda()).abs().max()))
            d0=t.from_numpy(grad[sl].copy()).cuda()[:4]
            eta=t.tensor(rate[i],device='cuda',dtype=a.dtype)
            # W' = W + eta * (g_source - g_neighbor). No receiver-specific gate or mask.
            u=(a.reshape(-1,a.shape[2])@a[:4].transpose(1,2))@d0
            u=(u-u[[1,0,3,2]]).view(4,8,s.W,s.H)*eta[:,None,None,None]
            z=h[None]+u
            pos=t.arange(4,device='cuda')[:,None]
            mix=z[pos,rows].flatten(0,1)
            chunks.append(t.cat([mix,h[4:]]))
            labs.append(t.cat([last[i,rows].flatten(),last[i,4:]]))
            norms.append(u.norm(dim=(-2,-1)).cpu().numpy())
            if i%20==0:s.log('apply '+str(i),2+i//10)
    assert check<.002
    x=t.cat(chunks);del chunks
    for j in range(20,40):
        s.fwd(x,j,40)
        if j%2:s.log('B'+str(j),15+4*(j-19))
    y=s.score(x,t.cat(labs)).view(101,24,11).cpu().numpy()
    err=float(abs(y[:,20:]-np.load(d/'base.npy')[:,4:]).max())
    assert err<.002 and np.isfinite(y).all()
    np.savez(s.out/'edit.npz',scores=y[:,:20].reshape(101,4,5,11),base=y[:,20:],norms=norms,rate=rate)
    write(s.out/'check.json',dict(entry=check,end=err,rows=rows.tolist(),paired=True))
if __name__=='__main__':launch(run)

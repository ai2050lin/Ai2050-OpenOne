from p4618_base import *
from p4616_roles import prep
@t.no_grad()
def run(rr):
    d=data18('capture1')
    info=read(L/'adapter.json')
    assert sha(L/'adapter.npz')==info['sha'] and sha(L/'learning.md')==info['protocol']
    file=np.load(L/'adapter.npz');assert np.array_equal(file['test'],test)
    coef=file['coeff'];N=len(coef);b=len(test)
    older=read(J/'rows.json')
    prep(older)
    ids=[int(4*i+j)for i in test for j in [0,1,2,3,404,405,406,407]]
    lens=t.tensor([[len(older[8*i+j]['ids'])-1 for j in range(4)]+[len(rr[4*i+j]['ids'])-1 for j in [0,1,2,3,404,405,406,407]]for i in test],device='cuda')
    u=t.from_numpy(np.load(d/'h8.npy',mmap_mode='r')[ids]).cuda()
    u=F.pad(u,(0,0,0,s.W-u.size(1)))
    for j in range(8,19):
        s.fwd(u,j,40)
        if j%3==0:s.log('recompute '+str(j),j-6)
    hh=np.load(J/'capture2/h19.npy',mmap_mode='r')
    gg=np.load(J/'capture2/grad.npy',mmap_mode='r')
    output=t.empty((2*N+1,b,12,s.W,s.H),device='cuda')
    with s.layers(19)as ls:
        for z,i in enumerate(test):
            sl=slice(8*i,8*i+4)
            src=t.from_numpy(hh[sl].copy()).cuda()
            grad=t.from_numpy(gg[sl].copy()).cuda()
            h,a=s.tapped(ls[0],t.cat([src,u[8*z:8*z+8]]))
            # Full matrix update for every position, identical on all prompts of a replica.
            out=(a.flatten(0,1)@a[:4].transpose(1,2))@grad
            weights=t.tensor(coef[:,z].reshape(-1,4),device='cuda',dtype=t.float32)
            output[0,z]=h
            output[1:,z]=h[None]+(weights@out.flatten(1)).view(2*N,12,s.W,s.H)
            if z%10==0:s.log('load '+str(i),14+z//6)
    del u,out,h,a
    x=output.flatten(0,2)
    for j in range(20,40):
        s.fwd(x,j,44)
        if j%2:s.log('edited B'+str(j),19+4*(j-19))
    scores=s.score(x,lens.flatten().repeat(1+2*N)).view(1+2*N,b,12,-1)[:,:,:,:11].cpu().numpy()
    natural=np.concatenate([np.load(J/'capture2/base.npy')[test,:4],np.load(d/'scores.npy')[ids,:11].reshape(b,8,11)],1)
    err=float(abs(scores[0]-natural).max())
    np.save(s.out/'scores.npy',scores)
    write(s.out/'check.json',dict(replay=err,sha=info['sha']))
    assert np.isfinite(scores).all() and err<.002
if __name__=='__main__':launch18(run)

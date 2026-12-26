from p4616_roles import prep
from p4616_base import *
@t.no_grad()
def run(rr):
    prep(rr)
    d=valid('roles1')
    ids=[int(14*i+j) for i in test for j in range(2,10)]
    x=t.from_numpy(np.load(d/'states20.npy')).view(2,len(ids),s.W,s.H).cuda()
    rs=[rr[i] for i in ids]
    last=t.tensor([len(r['ids'])-1 for r in rs],device='cuda')
    loc=region(rs)
    initial=float(((x[0]-x[1])*(loc<1)[...,None]).abs().max())
    assert initial<.002,initial
    write(s.out/'design.json',dict(ids=ids,bits=['inherited_question','B20-25','B26-31','B32-39'],one='silenced',method='clamp current name source every layer; identical prefix; suffix freely updated'))
    # Pure states are first and last arms. Before the next split both sources are kept intact.
    sig=[]
    for bit,(lo,hi) in enumerate([(20,26),(26,32),(32,40)],1):
        n=x.size(0)
        assert n==1<<bit
        x=x.repeat(2,1,1,1)
        for j in range(lo,hi):
            # Avoid clamping any suffix residual or different queries to donor states.
            for a,b in [(0,n),(n,2*n)]:
                donor=x[0 if a==0 else -1].clone()
                for k in range(a,b):
                    x[k]=t.where((loc==1)[...,None],donor,x[k])
                del donor
            s.fwd(x.flatten(0,1),j,48)
            if j%2:
                s.log('B'+str(j),int(100*([0,0,24,72][bit]+(j-lo+1)*n*2)/202))
        sig.append(s.score(x.flatten(0,1),last.repeat(2*n)).view(2*n,51,8,11).cpu().numpy())
    y=sig[-1]
    np.savez(s.out/'checkpoints.npz',b26=sig[0],b32=sig[1])
    old=np.load(d/'scores.npy')[:2,:,:8]
    replay=float(abs(y[[0,-1]]-old).max())
    np.save(s.out/'scores.npy',y)
    write(s.out/'check.json',dict(replay=replay,background=initial))
    assert np.isfinite(y).all() and replay<.002
if __name__=='__main__':launch16(run)

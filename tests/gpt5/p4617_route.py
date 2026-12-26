from p4616_roles import prep
from p4617_base import *
@t.no_grad()
def run(rr):
    prep(rr)
    d=verified('capture2')
    ids=[int(8*i+j) for i in range(101)for j in range(4,8)]
    rs=[rr[i] for i in ids]
    last=t.tensor([len(r['ids'])-1 for r in rs],device='cuda')
    loc=region(rs)
    x=t.from_numpy(np.load(d/'h8.npy',mmap_mode='r')[ids]).cuda()
    groups=read(Z/'parts.json')
    for j in range(8,20):
        if j<14:
            sel=t.tensor(groups[str(j)]['groups'],device='cuda').flatten()
            with s.layers(j)as ls:
                layer=ls[0]
                for i in range(0,len(ids),40):
                    sl=slice(i,i+40)
                    y,a=s.tapped(layer,x[sl])
                    y-=F.linear(a.index_select(-1,sel),layer.mlp.down_proj.weight.index_select(1,sel))*(loc[sl]==1)[...,None]
                    x[sl].copy_(y);del y,a
        else:s.fwd(x,j,40)
        if j%2:s.log('silenced B'+str(j),2*(j-7))
    healthy=t.from_numpy(np.load(d/'h20.npy',mmap_mode='r')[ids]).cuda()
    x=t.stack([healthy,x]);del healthy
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
                s.log('B'+str(j),24+int(75*([0,0,24,72][bit]+(j-lo+1)*n*2)/202))
        sig.append(s.score(x.flatten(0,1),last.repeat(2*n)).view(2*n,101,4,11).cpu().numpy())
    y=sig[-1]
    np.savez(s.out/'checkpoints.npz',b26=sig[0],b32=sig[1])
    old=np.load(d/'base.npy')[:,4:]
    replay=float(abs(y[0]-old).max())
    np.save(s.out/'scores.npy',y)
    write(s.out/'check.json',dict(replay=replay,background=initial))
    assert np.isfinite(y).all() and replay<.002
if __name__=='__main__':launch(run)

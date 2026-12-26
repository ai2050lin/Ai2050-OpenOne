from p4618_base import *
from p4616_roles import prep
@t.no_grad()
def run(rr):
    d=data18('capture1');prep(rr)
    ids=[*range(404),*range(808,len(rr))]
    rows=[rr[i]for i in ids]
    x=t.from_numpy(np.load(d/'h8.npy',mmap_mode='r')[ids]).cuda()
    healthy=t.from_numpy(np.load(d/'h20.npy',mmap_mode='r')[ids]).cuda()
    name=(region(rows)==1)[...,None]
    last=t.tensor([len(r['ids'])-1 for r in rows],device='cuda')
    groups=read(Z/'parts.json')
    for j in range(8,20):
        if j<14:
            sel=t.tensor(groups[str(j)]['groups'],device='cuda').flatten()
            with s.layers(j)as ls:
                l=ls[0]
                for i in range(0,len(ids),40):
                    sl=slice(i,i+40)
                    y,a=s.tapped(l,x[sl])
                    y-=F.linear(a.index_select(-1,sel),l.mlp.down_proj.weight.index_select(1,sel))*name[sl]
                    x[sl].copy_(y);del y,a
        else:s.fwd(x,j,40)
        if j%2:s.log('off '+str(j),2*(j-7))
    x=t.stack([healthy,t.where(name,x,healthy)])
    del healthy
    for j in range(20,40):
        if j==26:x=x.repeat(2,1,1,1)
        for k in range(1,len(x)):
            bad=(j<26 and k==1)or(26<=j<32 and k>=2)
            if not bad:x[k]=t.where(name,x[0],x[k])
            elif k!=len(x)-1:x[k]=t.where(name,x[-1],x[k])
        s.fwd(x.flatten(0,1),j,40)
        if j%2:s.log('mask '+str(j),25+int(3.65*(j-19)))
    y=s.score(x.flatten(0,1),last.repeat(4)).view(4,len(ids),-1).cpu().numpy()
    replay=float(abs(y[0]-np.load(d/'scores.npy')[ids]).max())
    assert replay<.002 and np.isfinite(y).all()
    write(s.out/'check.json',dict(replay=replay,masks=[0,2,4,6],rows=ids))
    np.save(s.out/'scores.npy',y)
if __name__=='__main__':launch18(run)

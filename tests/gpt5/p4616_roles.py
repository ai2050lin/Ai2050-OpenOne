from p4616_base import *
parts=['common','form','plant','question']
arms=['base','off']+parts+['eq_'+k for k in parts]+['keep_common','keep_plant']
def get(rr,ids):
    data=valid('capture1')
    rows=[rr[i]for i in ids]
    pos=t.arange(s.W,device='cuda')
    last=t.tensor([len(r['ids'])-1 for r in rows],device='cuda')
    return t.from_numpy(np.load(data/'h8.npy',mmap_mode='r')[ids]).cuda(),last,region(rows)
def prep(rr):
    s.W=max(len(r['ids'])for r in rr)
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
    s.rot=rope(t.empty(1,s.W,s.H,device='cuda'),t.arange(s.W,device='cuda')[None])
def down(x,l,sel,mask):
    n=len(arms);b=x.size(1)
    y,a=s.tapped(l,x.flatten(0,1));y=y.view_as(x)
    a=a.index_select(-1,sel.flatten()).reshape(n,b,s.W,4,32)
    w=l.mlp.down_proj.weight[:,sel.flatten()].view(s.H,4,32)
    def val(i,k):return F.linear(a[i,:,:,k],w[:,k])*mask
    y[1]-=sum(val(1,k)for k in range(4))
    choices=[]
    for k in range(4):
        y[2+k]-=val(2+k,k)
        choices.append(val(6+k,k))
    sizes=t.stack([q.norm(dim=(-2,-1))for q in choices])
    low=sizes.min(0).values
    for k,q in enumerate(choices):
        y[6+k]-=q*(low/sizes[k].clamp_min(1e-20))[:,None,None]
    for i,k in [(10,0),(11,2)]:y[i]-=sum(val(i,g)for g in range(4)if g!=k)
    return y,sizes
@t.no_grad()
def run(rr):
    prep(rr)
    ids=[int(14*i+j) for i in test for j in range(2,14)]
    x,last,loc=get(rr,ids)
    group=read(Z/'parts.json')
    write(s.out/'design.json',dict(arms=arms,ids=ids))
    x=x[None].repeat(len(arms),1,1,1);mag=[]
    for j in range(8,14):
        sel=t.tensor(group[str(j)]['groups'],device='cuda')
        norms=[]
        with s.layers(j)as ls:
            for i in range(0,len(ids),4):
                u=slice(i,i+4)
                y,h=down(x[:,u],ls[0],sel,(loc[u]==1)[...,None])
                x[:,u].copy_(y);norms.append(h.cpu())
                del y
        mag.append(t.cat(norms,1).numpy())
        s.log('role B'+str(j),3*(j-7))
    np.save(s.out/'norms.npy',np.stack(mag))
    x=x.flatten(0,1)
    for j in range(14,40):
        s.fwd(x,j,48)
        if j==19:np.save(s.out/'states20.npy',x.view(len(arms),51,12,s.W,s.H)[:2,:,:8].contiguous().cpu().numpy())
        if j%2:s.log('suffix B'+str(j),20+3*(j-14))
    y=s.score(x,last.repeat(len(arms))).view(len(arms),51,12,11).cpu().numpy()
    err=float(abs(y[0]-np.load(Z/'capture1/base.npy')[test,2:]).max())
    np.save(s.out/'scores.npy',y);write(s.out/'check.json',dict(err=err))
    assert np.isfinite(y).all() and err<.002,err
if __name__=='__main__':launch16(run)

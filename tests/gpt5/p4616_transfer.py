from p4616_roles import prep,get
from p4616_base import *
arms=['base','off','same','wrong','alias','wrongAlias','avgAlias','reverse','center','plus','minus']
def mapping(rows):
    n=len(rows)
    idx=np.arange(n).reshape(-1,2,4)
    donors=np.stack([idx[:,::-1,:][:,:,[j^k for j in range(4)]].flatten()for k in range(4)])
    W=np.zeros((4,n,s.W,s.W),np.float32)
    for k,ix in enumerate(donors):
        for i,(a,j) in enumerate(zip(rows,ix)):
            b=rows[j];u=a['end']-a['start'];v=b['end']-b['start']
            assert a['pair']==b['pair'] and a['q']!=b['q'] and (a['form']!=b['form'])==bool(k&2) and (a['id']!=b['id'])==bool(k&1)
            aa=np.arange(u)[:,None]*v;bb=np.arange(v)[None,:]*u
            align=np.maximum(np.minimum(aa+v,bb+u)-np.maximum(aa,bb),0)/v
            assert np.allclose(align.sum(1),1) and np.allclose(align.sum(0),u/v)
            if k==0:assert u==v and a['ids'][a['start']:a['end']]==b['ids'][b['start']:b['end']]
            W[k,i,a['start']:a['end'],b['start']:b['end']]=align
    pos=t.arange(s.W,device='cuda')[None]
    rev=t.tensor([r['start']+r['end']-1 for r in rows],device='cuda')[:,None]-pos
    return t.tensor(donors,device='cuda'),t.from_numpy(W).cuda(),rev.clamp(0,s.W-1)
@t.no_grad()
def run(rr):
    prep(rr)
    ids=[int(14*i+j)for i in test for j in range(2,10)]
    x,last,loc=get(rr,ids)
    N=len(arms);n=len(ids)
    donors,W,rev=mapping([rr[i]for i in ids])
    write(s.out/'design.json',dict(ids=ids,arms=arms))
    group=read(Z/'parts.json')
    x=x[None].repeat(N,1,1,1)
    for j in range(8,14):
        sel=t.tensor(group[str(j)]['groups'],device='cuda').flatten()
        with s.layers(j)as ls:
            layer=ls[0];chunks=[]
            for z in x.view(-1,s.W,s.H).split(48):
                y,a=s.tapped(layer,z);z.copy_(y)
                chunks.append(a.index_select(-1,sel))
                del y,a
            u=t.cat(chunks).view(N,n,s.W,-1)
            down=layer.mlp.down_proj.weight.index_select(1,sel)
            same,wrong,alias,bad=W@u[0,donors]
            center=(same+wrong)/2;d=(alias-bad)/2
            for k,v in enumerate([0,same,wrong,alias,bad,(alias+bad)/2,alias[t.arange(n)[:,None],rev],center,center+d,center-d],1):
                x[k]+=F.linear((v-u[k])*(loc==1)[...,None],down)
            del u,chunks
        s.log('joint B'+str(j),3*(j-7))
    x=x.flatten(0,1)
    for j in range(14,40):
        s.fwd(x,j,48)
        if j%2:s.log('suffix B'+str(j),20+3*(j-14))
    y=s.score(x,last.repeat(N)).view(N,51,8,11).cpu().numpy()
    replay=float(abs(y[:2]-np.load(valid('roles1')/'scores.npy')[:2,:,:8]).max())
    np.save(s.out/'scores.npy',y);write(s.out/'check.json',dict(replay=replay))
    assert replay<.002 and np.isfinite(y).all()
if __name__=='__main__':launch16(run)

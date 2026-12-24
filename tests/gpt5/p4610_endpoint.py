"""Frozen shallow forecasts, full-path interventions and receiver derivatives."""
from p4610_base import *
def run():
    assert s.tag=='qwen'
    d=verify('lead1');e=verify(sys.argv[3]);tr=verify('trace1')
    f=read(B/'lock1/freeze.json')
    assert f['lead']==sha(d/'done.json') and f['pred']==sha(B/'lock1/prediction.npz')
    rows=read(d/'inputs.json')['rows']
    _,last=inputs([r['ids']for r in rows]);del _
    s.init_scores()
    src=R/'qg2/factors.npz'
    assert sha(src)==read(R/'qg2/receipt.json')['factors']
    write(s.out/'inputs.json',dict(lock=sha(B/'lock1/freeze.json'),extra=sha(e/'done.json'),factors=sha(src),arms=['base','ko','single','random','control','triple','minor','norm','cut19','rescue19']))
    with np.load(src)as fp:
        a=t.from_numpy(fp['a'][:,0]).cuda()
        b=t.from_numpy(fp['b'][:,0]).cuda()
    H=s.H;W=s.W
    x=t.from_numpy(np.load(d/'h19.npy')).cuda()
    extra=t.from_numpy(np.load(e/'h19.npy')).cuda()
    x=t.cat([x[:320],extra,x[:128],x[320:]])
    assert x.shape==(768,W,H)
    y=t.empty((768,3,W,H),device='cuda')
    vals=[];new_u=[];effects=[]
    with t.no_grad(),s.layers(19)as L:
        l=L[0];col=l.mlp.down_proj.weight[:,11380]
        for start0 in range(0,len(x),16):
            sl=slice(start0,start0+16);z,u=s.tapped(l,x[sl])
            if start0==0:restore=u[0,0,11380].clone()
            if 512<=start0<640:
                patch=0 if start0<576 else restore
                z[:,0]+=(patch-u[:,0,11380,None])*col
                u[:,0,11380]=patch
            if start0>=640:new_u.append(u.clone())
            vals.append(t.stack([x[sl,0,731],u[:,0,11380],u[:,0].norm(dim=1)],1))
            ix=(t.arange(start0,start0+16,device='cuda')%64)//2 if start0<640 else t.full((16,),24+(start0-640)//16,device='cuda',dtype=t.long)
            delta=(u[:,None]@a[ix].transpose(-1,-2))@b[ix]
            y[sl,0]=z;y[sl,1:]=z[:,None]+delta
            if start0>=640:effects.append(delta.clone())
    del x,extra,z,u,delta
    u=t.cat(new_u);du=t.cat(effects);del new_u,effects
    np.save(s.out/'states.npy',t.cat(vals).cpu().numpy())
    s.log('B19',6)
    cache={}
    with t.no_grad():
        for j in range(20,40):
            if j%4==0:cache[j]=y[640:,0].cpu()
            s.fwd(y.flatten(0,1),j)
            s.log('B'+str(j),9+2*(j-20))
        right=t.cat([last[:64].repeat(10),last[64:]])
        scores=s.score(y.flatten(0,1),right.repeat_interleave(3)).view(768,3,11).cpu().numpy()
        err=float(np.max(abs(scores[:64,0].reshape(32,2,11)-np.load(tr/'full.npz')['scores'][1])))
        assert err<.001 and np.isfinite(scores).all(),err
        np.save(s.out/'scores.npy',scores)
        write(s.out/'check.json',dict(replay=err))
    end=y[640:,0].clone().requires_grad_(True);del y
    out=s.score(end,last[64:])
    labels=t.tensor([r['new']for r in s.doc['pairs'][24:]],device='cuda').repeat_interleave(16)
    m=out.gather(1,labels[:,None]).squeeze(1)-out.masked_fill(labels[:,None]==t.arange(11,device='cuda'),-t.inf).max(1).values
    grad=t.autograd.grad(m.sum(),end)[0]
    for j in range(36,19,-4):
        q=cache.pop(j).cuda()
        with s.layers(j,4)as L:
            for z,v in zip(q.split(16),grad.split(16)):
                z=z.detach().requires_grad_(True);h=z
                for l in L:h=s.block(l,h)
                v.copy_(t.autograd.grad(h,z,v)[0])
        s.log('grad '+str(j),52+(36-j)*2)
    assert t.isfinite(grad).all()
    b=b[24:].repeat_interleave(16,0)
    def dot(z,q):return (z@q.transpose(-1,-2)).square().sum((-1,-2))
    def cka(z,q):return dot(z,q)/(dot(z,z)*dot(q,q)).sqrt()
    D=cka(grad[:,None],b)
    K=(du*grad[:,None]).sum((-1,-2))
    np.savez(s.out/'observed.npz',D=D.cpu(),K=K.cpu(),grad=grad.cpu())
if __name__=='__main__':start(run)

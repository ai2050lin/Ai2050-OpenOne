from p4615_base import *
def run(rr,last,loc,x):
    checkpoints={}
    with t.no_grad():
        for j in range(7,40):
            if j in range(8,40,4):checkpoints[j]=x.cpu()
            s.fwd(x,j,16)
            if j%4==3:s.log('forward '+str(j),j)
    raw=s.score(x.requires_grad_(True),last)
    y=raw.detach().cpu().numpy()
    cmp=np.load(B/'test1/obs.npz')['scores'][...,0,:].reshape(256,11)
    err=float(abs(y-cmp).max());assert err<.002,err
    labels=t.tensor([s.doc['pairs'][r['pair']]['new']for r in rr],device='cuda')
    margin=raw.gather(1,labels[:,None])[:,0]-raw.masked_fill(labels[:,None]==t.arange(11,device='cuda'),-t.inf).amax(1)
    grad=t.autograd.grad(margin.sum(),x)[0]
    del x
    bank={}
    for lo in range(36,7,-4):
        with s.layers(lo,4)as ls:
            tmp=checkpoints.pop(lo)
            for i in range(0,len(rr),12):
                sl=slice(i,i+12);u=tmp[sl].cuda().requires_grad_(True)
                z=u; cache={}
                for j,l in enumerate(ls,lo):
                    if j<14:
                        def tap(m,a):cache[j]=a[0]
                        h=l.mlp.down_proj.register_forward_pre_hook(tap)
                        try:z=s.block(l,z)
                        finally:h.remove()
                    elif j<20:
                        def track(q,k,v,**kw):
                            out=native(q,k,v,**kw)
                            with t.no_grad():part=component(q,k,v,loc[sl],kw)
                            cache[j]=(out,part)
                            return out
                        with patch.object(F,'scaled_dot_product_attention',track):z=s.block(l,z)
                    else:z=s.block(l,z)
                gs=t.autograd.grad(z,[u]+[v if j<14 else v[0]for j,v in cache.items()],grad[sl])
                grad[sl].copy_(gs[0])
                with t.no_grad():
                    for (j,v),d in zip(cache.items(),gs[1:]):
                        if j<14:
                            a=v*(loc[sl,:,None]==1)
                            dot=a*d
                            mag=a.square().sum(1).sqrt()*ls[j-lo].mlp.down_proj.weight.norm(dim=0)
                        else:
                            query=(loc[sl]==2)&(t.arange(s.W,device='cuda')<=last[sl,None])
                            a=v[1]*query[:,None,:,None]
                            dot=(a*d).sum(-1).transpose(1,2)
                            mag=a.square().sum((-1,-2)).sqrt()
                        feat=t.stack([dot.sum(1),dot.abs().sum(1),mag],1)
                        bank.setdefault(j,[]).append(feat.cpu().numpy())
                del gs,u,z,cache
            del tmp
        s.log('back '+str(lo),42+(36-lo)*2)
    stats={str(j):np.concatenate(bank[j]) for j in sorted(bank)}
    assert all(np.isfinite(v).all()for v in stats.values())
    np.savez(s.out/'trace.npz',**stats,scores=y)
    write(s.out/'check.json',dict(error=err,metrics=['signed','absolute','magnitude'],order='test1/rows',labels=labels.cpu().tolist()))
if __name__=='__main__':launch(run)

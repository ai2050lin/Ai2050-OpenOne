"""GLM native markers. Intervene at down inputs, exchange outgoing KV only on later queries."""
from p4611_base import *
from unittest.mock import patch
F=t.nn.functional
native=F.scaled_dot_product_attention
group=['unit','weak','erase','top','K','V','KV','reverse']
names=['base']+['B4'+k for k in group]+['both']+['B38'+k for k in group]
def edit(l,x,pos,rec):
    z,u=s.tapped(l,x)
    a=u[:,pos]
    order=a[0].abs().argsort(descending=True)
    top,weak=order[0],order[127]
    assert (a.abs().argmax(-1)==top).all()
    W=l.mlp.down_proj.weight
    full=a@W.T
    main=a[:,top,None]*W[:,top]
    side=a[:,weak,None]*W[:,weak]
    delta=t.stack([main,side,full,full-main,main,main,main,main*0])
    rec.append(dict(pos=pos,top=int(top),weak=int(weak),energy=float(a[0,top].square()/a[0].square().sum()),u=float(a[0,top]),write=float(main[0].norm()),total=float(full[0].norm())))
    return z,delta
def exchange(l,X,pos,offset):
    # arms x items x time x dim, first group always intact, next group donor of damage
    g,n,w,h=X.shape
    calls=[]
    def op(q,k,v,**kw):
        assert kw['is_causal'] and kw['attn_mask'] is None
        calls.append(1)
        clean=native(q,k,v,**kw)
        K=k.clone().view(g,n,*k.shape[1:])
        V=v.clone().view(g,n,*v.shape[1:])
        b=offset
        K[[b+4,b+6],:,:,pos]=K[0,:,:,pos]
        V[[b+5,b+6],:,:,pos]=V[0,:,:,pos]
        K[b+7,:,:,pos]=K[b,:,:,pos]
        V[b+7,:,:,pos]=V[b,:,:,pos]
        mod=native(q,K.flatten(0,1),V.flatten(0,1),**kw)
        mod[:,:,:pos+1]=clean[:,:,:pos+1]
        return mod
    with patch.object(F,'scaled_dot_product_attention',op):
        y=s.block(l,X.flatten(0,1)).view_as(X)
    assert len(calls)==1
    return y
@t.no_grad()
def run():
    assert s.tag=='glm'
    rows=read(U/'joint.json')['joint']
    ids=read(U/'common1/pool.json')['ids']
    idx=sum([a['indices']for a in rows],[])
    assert len(set(idx))==108
    x,last=inputs([ids[i] for i in idx])
    assert all(ids[i][:2]==[151331,151333]for i in idx)
    s.init_scores()
    facts=[]
    for j in range(4):s.fwd(x,j)
    with s.layers(4) as L:
        z,d=edit(L[0],x,1,facts)
        X=z[None].repeat(10,1,1,1)
        X[1:9,:,1]-=d
        X[9]=X[1]
        del z,d,x
    s.log('first KO',10)
    for j in range(5,40):
        with s.layers(j) as L:
            l=L[0]
            if j==38:
                assert t.equal(X[9,:,0],X[0,:,0])
                keep=[]
                def grab(mod,args):
                    assert t.equal(args[0][:3,0],args[0][-3:,0])
                    keep.append(args[0][:3,0].clone())
                hook=l.mlp.down_proj.register_forward_pre_hook(grab)
                # position 0 in double arm cannot have received position 1 at B4
                for h in X.split(3,1):h.copy_(exchange(l,h,1,1))
                hook.remove()
                assert t.equal(X[9,:,0],X[0,:,0])
                bank=t.cat(keep)
                a=bank[0]
                order=a.abs().argsort(descending=True)
                top,weak=order[0],order[127]
                W=l.mlp.down_proj.weight
                assert (bank.abs().argmax(-1)==top).all()
                full=bank@W.T
                main=bank[:,top,None]*W[:,top]
                side=bank[:,weak,None]*W[:,weak]
                facts.append(dict(pos=0,top=int(top),weak=int(weak),energy=float(a[top].square()/a.square().sum()),u=float(a[top]),write=float(main[0].norm()),total=float(full[0].norm()),range=float((bank-a).abs().max())))
                d=t.stack([main,side,full,full-main,main,main,main,main*0])
                tail=X[0:1].repeat(8,1,1,1)
                tail[:,:,0]-=d
                X[9,:,0]-=d[0]
                X=t.cat([X,tail])
                del d,tail,W
            elif j==39:
                for h in X.split(3,1):
                    y=exchange(l,h[:10],1,1)
                    z=exchange(l,t.cat([h[:1],h[10:]]),0,1)
                    h.copy_(t.cat([y,z[1:]]))
            else:
                for h in X.split(3,1):h.copy_(exchange(l,h,1,1))
        if j%2==1:s.log('block '+str(j),j*2+10)
    score=s.score(X.flatten(0,1),last.repeat(len(names))).view(len(names),108,11).cpu().numpy()
    e=np.load(U/'common1/glm.npz')['scores'][idx]
    err=[abs(score[0]-e).max()]
    for a in [1,10]:
        err.extend([abs(score[a+6]-score[0]).max(),abs(score[a+7]-score[a]).max()])
    np.save(s.out/'scores.npy',score)
    write(s.out/'info.json',dict(names=names,idx=idx,units=facts,errors=list(map(float,err))))
    print(facts,err,flush=True)
    assert err[0]<.001 and max(err)<.002 and np.isfinite(score).all()
if __name__=='__main__':start(run)

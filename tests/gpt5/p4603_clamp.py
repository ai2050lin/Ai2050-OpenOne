"""Restore only prefix to suffix reads, keeping the edited prefix recursion untouched."""
from p4603_forecast import *
@t.no_grad()
def run(p,d):
    check(E/'clamp.md',p['design']['clamp'])
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    dr=E/'grad1/local';n=len(doc['pairs']);W=doc['width']
    # 17 rows per question: natural + four edits x (free, K, V, KV)
    ix=np.arange(n*16).reshape(n,16)[:,receivers].ravel()
    indices=t.tensor(ix,device='cuda').repeat_interleave(17)
    end=t.tensor([doc['rows'][i]['end']for i in ix],device='cuda')
    mask=t.arange(W,device='cuda')[None,:]<end[:,None]
    a,r,h0=[np.load(f,mmap_mode='c')for f in [dr/'a.npy',dr/'d.npy',G/'h19.npy']]
    c=t.from_numpy(np.load(E/'plan.npz')['coef'][1:]).float().cuda()
    y=t.empty((len(ix),17,W,5120),device='cuda')
    with group(19,20)as layers:
        for i in range(n):
            sl=slice(i*4,i*4+4);taps=[]
            h=block(layers[0],t.from_numpy(h0[ix[sl]]).cuda(),taps=taps)
            prod=taps[-1][0].flatten(0,1)@t.from_numpy(a[i]).cuda().flatten(0,1).T
            v=t.from_numpy(r[i,use]).cuda()
            bump=prod@(v[None,None]*c[:,i,:,:,None,None]).flatten(2,3)
            out=h[:,None]+bump.view(4,4,W,5120).transpose(0,1)
            y[sl,0]=h;y[sl,1:]=out.repeat_interleave(4,1)
        del h,taps,prod,v,bump,out
    del layers
    log('loaded',1,21)
    def clamp(L,h,m):
        def patch(offset):
            def hook(module,args,u):
                # h rows per query are ordered [base, (free,K,V,KV)*4].
                w=u.view(len(m),17,W,-1)
                z=w[:,1:].view(len(m),4,4,W,-1)
                for branch in [offset,3]:
                    v=z[:,:,branch]
                    v.copy_(t.where(m[:,None,:,None],w[:,0,None],v))
                return u
            return hook
        hooks=[L.self_attn.k_proj.register_forward_hook(patch(1)),L.self_attn.v_proj.register_forward_hook(patch(2))]
        try:out=block(L,h.flatten(0,1)).view_as(h)
        finally:
            for handle in hooks:handle.remove()
        # Restore prefix outputs from the free branch (causality).
        z=out[:,1:].view(len(m),4,4,W,-1)
        z[:,:,1:]=t.where(m[:,None,None,:,None],z[:,:,:1],z[:,:,1:])
        return out
    for l in range(20,40):
        with group(l,l+1)as L:
            if 26<=l<=31:
                for i in range(0,len(y),2):
                    chunk=y[i:i+2];chunk.copy_(clamp(L[0],chunk,mask[i:i+2]))
            elif l<26:
                # Only the baseline and free branches needed until the fork.
                for i in range(0,len(y),4):
                    chunk=y[i:i+4]
                    u=chunk[:,[0,1,5,9,13]]
                    u=block(L[0],u.flatten(0,1)).view_as(u)
                    chunk[:,0]=u[:,0];chunk[:,1:]=u[:,1:].repeat_interleave(4,1)
                del u
            else:
                for chunk in y.view(-1,W,5120).split(24):chunk.copy_(block(L[0],chunk))
            del chunk
        del L
        log('block '+str(l),l-18,21)
    z=score(y.view(-1,W,5120),indices).cpu().numpy().reshape(n,4,17,11)
    err0=float(abs(z[:,:,0]-np.load(G/'base.npy')[ix].reshape(n,4,11)).max())
    out=z[:,:,1:].reshape(n,4,2,2,4,11).transpose(2,0,3,4,1,5)
    prev=np.load(E/'reload1/local/output.npz')['main'][:,1:][:,:,:,receivers].transpose(1,0,2,3,4)
    err1=float(abs(out[:,:,:,0]-prev).max())
    print('replay',err0,err1,flush=True)
    need(np.isfinite(out).all()and max(err0,err1)<.0005,'replay')
    np.save(d/'scores.npy',out);save(d/'check.json',dict(base=err0,free=err1))
if __name__=='__main__':
    sealed63('grad1');valid63('reload1')
    launch63(sys.argv[-1],run,clamp=sha(E/'clamp.md'),sealed=sha(E/'seal.json'))

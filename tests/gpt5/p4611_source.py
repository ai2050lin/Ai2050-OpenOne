"""Distinguish pre-existing state from the change at B19. Diagnostic position masks only."""
from p4611_glm import *
from p4611_forecast import batch
names=['base','ko','lateK','lateV','lateKV']
def routed(l,x):
    g,n,w,h=x.shape
    def intercept(q,k,v,**kw):
        z=native(q,k,v,**kw)
        K=k.clone().reshape(g,n,*k.shape[1:])
        V=v.clone().reshape(g,n,*v.shape[1:])
        K[[2,4],:,:,0]=K[0,:,:,0]
        V[[3,4],:,:,0]=V[0,:,:,0]
        y=native(q,K.flatten(0,1),V.flatten(0,1),**kw)
        y[:,:,0]=z[:,:,0]
        return y
    with patch.object(F,'scaled_dot_product_attention',intercept):
        return s.block(l,x.flatten(0,1)).reshape_as(x)
@t.no_grad()
def run():
    assert s.tag=='qwen'
    d=verify('early1');ref=verify('q1')
    rows=batch()[-64:]
    x,last=inputs([r['ids'] for r in rows]);s.init_scores()
    x=t.from_numpy(np.load(d/'h7.npy')).cuda()
    for j in range(7,19):
        s.fwd(x.flatten(0,1),j,16)
        if j%2:s.log('B'+str(j),2*(j-6))
    with np.load(R/'qg2/factors.npz')as f:
        a=t.from_numpy(f['a'][:,0]).cuda();b=t.from_numpy(f['b'][:,0]).cuda()
    y=t.empty((2,64,7,s.W,s.H),device='cuda')
    with s.layers(19)as L:
        for i,v in enumerate(x.split(8,1)):
            sl=slice(i*8,i*8+8)
            z,u=s.tapped(L[0],v.flatten(0,1))
            z=z.reshape_as(v);u=u.reshape(2,8,s.W,-1)
            pair=t.arange(i*8,i*8+8,device='cuda')//2
            delta=(u[:,:,None]@a[pair].transpose(-1,-2))@b[pair]
            y[:,sl]=z[:,:,None]
            y[:,sl,1:3,:,:]+=delta
            y[:,sl,3:5,0]+=delta[:,:,:,0]
            y[:,sl,5:7,1:]+=delta[:,:,:,1:]
    del x,v,z,u,delta
    X=y[[0,1,1,1,1]].flatten(1,2)
    del y
    s.log('B19 separated',26)
    for j in range(20,40):
        with s.layers(j)as L:
            for chunk in X.split(8,1):chunk.copy_(routed(L[0],chunk))
        if j%2:s.log('B'+str(j),26+int(3.6*(j-19)))
    score=s.score(X.flatten(0,1),last.repeat_interleave(7).repeat(5)).reshape(5,32,2,7,11).cpu().numpy()
    prior=np.load(ref/'all.npz')['scores'][[0,1,10]]
    err=abs(score[[0,1,4],:,:,:3]-prior).max(axis=(1,2,3,4))
    np.save(s.out/'scores.npy',score)
    write(s.out/'check.json',dict(arms=names,errors=err.tolist(),update=['none','allA','allB','firstA','firstB','restA','restB']))
    assert max(err)<.002 and np.isfinite(score).all()
if __name__=='__main__':start(run)

from p4592_tables import *
penalties=[.0001,.01,.1,.3,1.,3.]
def anchor_mat(stage):
    d=verify92(stage)
    plan=jsonread(d.parent/'offline_plan.json')['design'];check(D/'anchor.md',plan['designPlan']);check(D/'anchorPanel.json',plan['anchors'])
    q=np.load(d/'cases.npy');s=np.load(d/'scores.npz')
    z=np.full((96,6,6,11),np.nan);g,j,_,a,b0,rec,k,v=q.T
    actual=np.stack([donors(x,y) for x,y in zip(g,j)])
    need(np.array_equal(k,actual[np.arange(len(k)),a])and np.array_equal(v,actual[np.arange(len(v)),b0]),'anchor alignment')
    z[2*g+j,a,b0]=s['y']
    natural=s['full'][(6*np.arange(48)[:,None]+np.arange(2)).ravel()].astype(float)
    need(np.max(abs(natural-z[:,0,0]))<.0002,'anchor replay')
    need(np.isnan(z).sum()==96*11*(16 if stage=='anchor1'else 19),'anchor shape')
    return cent(z),cent(natural)
def parts(z,n):
    a=z[:,:n,:n];r=z[:,n:,:n];c=z[:,:n,n:]
    add=r.mean(2,keepdims=True)+c.mean(1,keepdims=True)-a.mean((1,2),keepdims=True)
    # subtract anchor means on each side, then apply core generalized inverse
    rv=r-a.mean(1,keepdims=True)
    cv=c-a.mean(2,keepdims=True)
    return add,(rv-rv.mean(2,keepdims=True)),(cv-cv.mean(1,keepdims=True)),dc(a)
def estimate(z,n,ridge,rank):
    add,x,y,a=parts(z,n)
    x,y,a=[v.transpose(0,3,1,2)for v in (x,y,a)]
    u,s,v=np.linalg.svd(a,full_matrices=False)
    factor=s/(s*s+max(1.e-16,ridge));factor[:,:,rank:]=0
    inv=(v.swapaxes(-1,-2)*factor[:,:,None,:])@u.swapaxes(-1,-2)
    return add+(x@inv@y).transpose(0,2,3,1)
def controls(z,n,nat):
    form=np.array([0,1,1,0,0,1])[n:]
    i=np.arange(n,6);shape=(len(z),6-n,6-n,11)
    return dict(add=parts(z,n)[0],zero=np.broadcast_to(nat[:,None,None],shape),
        copy=np.broadcast_to(z[:,form[:,None],form[None,:]],shape),
        form=z[:,i[:,None],form[None,:]]+z[:,form[:,None],i[None,:]]-z[:,form[:,None],form[None,:]],
        col=np.broadcast_to(z[:,:1,n:],shape))
def select(dev,n,rank):
    a=[np.mean((estimate(dev,n,r,rank)-dev[:,n:,n:])**2)for r in penalties]
    return penalties[int(np.argmin(a))],a
def freeze():
    guard()
    need(not (D/'anchorSeal.json').exists() and not (D/'rest1').exists(),'frozen')
    z,nat=anchor_mat('anchor1');dev=cent(tables('dev')[0])
    lam,curve=select(dev,2,1)
    out=controls(z,2,nat)
    out.update(low=estimate(z,2,lam,1),unregularized=estimate(z,2,0,1))
    need(all(np.isfinite(v).all()for v in out.values()),'blind')
    np.savez(D/'anchorPred.npz',**out)
    save(D/'anchorSeal.json',dict(time=clock(),pred=sha(D/'anchorPred.npz'),code=sha(Path(__file__)),protocol=sha(D/'anchor.md'),parent=sha(D/'anchor1/local/index.json'),ridge=lam,curve=curve))
    print(lam,curve,sha(D/'anchorSeal.json'))
if __name__=='__main__':freeze()

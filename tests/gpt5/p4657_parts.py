from p4657_predict import *
def parts(tg,stage):
    m=read(B/'meta.json')
    n=len(m['test']);l=len(m['train'])
    raw=np.load(B/(tg[0]+'2/write.npy'),mmap_mode='r')
    cal=raw[:8*l].reshape(2,l,4,-1).astype(float)
    mid=raw[8*l:].reshape(2,2,n,2,-1)
    delta=(mid[:,:,:,1].astype(float)-mid[:,:,:,0])
    H=delta.shape[-1]
    W=np.load(B/(tg+'_W.npy'))
    obs=delta.copy();pred=np.zeros((5,2,n,H))
    rand=np.random.default_rng(4657).normal(size=delta.shape[1:])
    avg=rand.copy();control=rand.copy()
    ortho=0.;bases={}
    for pl in (0,1):
        tr,te=[np.flatnonzero([int(o['panel']=='plant')==pl for o in m[k]])for k in ('train','test')]
        avg4=cal[:,tr].mean(1)
        M=(avg4[:,1:]-avg4[:,:1]).reshape(6,H)
        U,sv=np.linalg.qr(M.T)
        assert np.min(abs(sv.diagonal()))>1e-7
        bases[str(pl)]=U
        def proj(x):return x-(x@U)@U.T
        obs[:,:,te]=proj(delta[:,:,te])
        rand[:,te]=proj(rand[:,te])
        target=proj(cal[:,tr,1]-cal[:,tr,0])
        avg[:,te]=target.mean(1,keepdims=True)
        for j in range(2):
            pred[:,j,te]=W[:,j,te][:,:,tr]@target[j]
        ortho=max(ortho,float(abs(np.concatenate([obs[:,:,te].reshape(-1,H),pred[:,:,te].reshape(-1,H),rand[:,te].reshape(-1,H)])@U).max()))
    np.savez(stage/'bases.npz',**bases)
    assert ortho<1e-8 and abs(avg).max()<1e-8
    r,mix=obs
    for i,v in enumerate(m['test']):
        ix=[j for j,u in enumerate(m['test'])if v['panel']==u['panel'] and v['group']!=u['group']]
        control[:,i]=r[:,ix].mean(1)
    pair=np.arange(n)^1
    true=r[::-1];wrong=true[:,pair]
    def norm(x):return np.linalg.norm(x,axis=-1,keepdims=True)
    def match(x):return x*(norm(true)/norm(x))
    D=(r-r[:,pair])/2;common=r-D
    pd=(pred[-1]-pred[-1][:,pair])/2
    assert abs(pd+pd[:,pair]).max()<1e-10
    # Each entry is a replacement for the projected response only.
    choices=dict(native=r,erase=r*0,alias=true,wrong=wrong,matched=match(wrong),random=match(rand),
        calibration=avg,peers=control,nameSwap=mix,tailSwap=mix[:,pair],joint=pred[-1],
        pairErase=common,pairAlias=common+D[::-1],pairWrong=common-D[::-1],pairJoint=common+pd,own=common+D)
    diff=np.stack([(v-r).astype('f') for v in choices.values()])
    assert np.isfinite(diff).all()
    np.savez(stage/'components.npz',r=r.astype('f'),mix=mix.astype('f'),pred=pred.astype('f'),delta=delta[0].astype('f'))
    write(stage/'spec.json',list(choices))
    return diff,ortho

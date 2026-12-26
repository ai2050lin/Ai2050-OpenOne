from p4633_ach import *
@t.no_grad()
def run():
    rr=material()
    src=valid33('ach1')
    assert rr==read(src/'inputs.json')
    start,stop=[t.tensor([r[k]for r in rr],device='cuda')for k in ['start','stop']]
    x,last=engine.inputs([r['ids']for r in rr])
    for j in range(8):s.fwd(x,j,32)
    idx=t.arange(s.W,device=x.device)[None,:]
    mask=((idx>=start[:,None])&(idx<stop[:,None]))[:,:,None]
    flip=t.arange(len(rr),device=x.device)^1
    leftstop=t.minimum(stop,stop[flip])
    z,ref,_,err=cross(x,start,leftstop)
    inc=(ref-x)*mask;zero=t.where(mask,x,ref)
    length=stop-start
    a=(idx-start[:,None])/length[:,None];b=a+1/length[:,None]
    def transfer(d):
        l=(t.minimum(b[:,:,None],b[d,None,:])-t.maximum(a[:,:,None],a[d,None,:])).clamp_min(0)
        v=((l*length[:,None,None])@inc[d])*mask
        return zero+v*(inc.norm(dim=(1,2))/v.norm(dim=(1,2)).clamp_min(1e-10))[:,None,None]
    ix=t.arange(len(rr),device=x.device).view(5,6,2)
    nex=ix.roll(-1,1)
    same=nex.clone()
    same[:4,:,1]=nex[:4,:,1].roll(-1,0)
    assert all(rr[i]['name']!=rr[k]['name']for i,k in enumerate(same.flatten().tolist())if i<48 and i%2)
    # Only groups 1 and 4 have both forms, other rows are masked from cross-name analysis.
    assert rr[12]['group']==rr[48]['group']
    other=nex[[0,4,2,3,1]]
    extra=[zero,transfer(nex.flatten()),transfer(nex.flip(2).flatten()),transfer(same.flatten()),transfer(other.flatten()),transfer(other.flip(2).flatten())]
    u=t.cat([z[:4],t.stack(extra)])
    for j in range(14,40):
        s.fwd(u.flatten(0,1),j,32)
        s.log('transfer B'+str(j),36+int(2.4*(j-13)))
    y=t.stack([s.score(a,last)for a in u]).cpu().numpy()
    ref0=np.load(src/'y.npy')
    replay=float(abs(y[[0,4]]-ref0[[0,7]]).max())
    assert replay<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(replay=replay,err=err,donors=[u.flatten().tolist()for u in [nex,nex.flip(2),same,other,other.flip(2)]],alias_groups=[1,4],same_white_groups=[0,1,2,3],arms=['nat','leftG','leftR','leftGR','zero','next','swapped','otherWhite','alias','aliasSwap']))
if __name__=='__main__':launch(run)
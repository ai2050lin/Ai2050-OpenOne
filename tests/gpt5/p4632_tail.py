from p4632_jet import *
@t.no_grad()
def run():
    f=done32('jet1')
    d,pp=panel();info=read(f/'meta.json');ix=info['ix']
    assert pp==read(f/'pick.json')
    _,last=engine.inputs([d['rows'][i]['ids'] for i in ix]+[[0]*28]);last=last[:-1]
    x=t.from_numpy(np.load(B/'early1/n0.npy',mmap_mode='r')[ix]).cuda()
    mask=masks(last)[0][:,:20]
    states=t.from_numpy(np.load(f/'states.npy',mmap_mode='r').copy()).cuda()
    # The natural branch uses original P4631 hs14. Arm 0 rebuilds from center and half-difference.
    z=x.repeat(len(states)+1,1,1,1)
    z[:-1,:,:20]=t.where(mask[...,None],states,x[:,:20])
    del x,states
    for j in range(14,40):
        s.fwd(z.flatten(0,1),j,40)
        s.log('tail B'+str(j),3+int((j-13)*3.6))
    y=t.stack([s.score(w,last)for w in z]).cpu().numpy()
    old=np.load(B/'test1/y.npy')[0,ix]
    err=[float(np.abs(y[i]-old).max())for i in [0,-1]]
    print(err)
    assert max(err)<.002 and np.isfinite(y).all()
    np.save(s.out/'scores.npy',y)
    write(s.out/'meta.json',dict(err=err,deps=sha(f/'done.json')))
if __name__=='__main__':launch32(run)

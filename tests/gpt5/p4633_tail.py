from p4633_base import *
@t.no_grad()
def run():
    f=valid33('path1')
    d,pp=panel();ix=read(f/'lock.json')['ix']
    _,last=engine.inputs([d['rows'][i]['ids']for i in ix]+[[0]*28]);last=last[:-1]
    mask=masks(last)[0][:,:20]
    ref=t.from_numpy(np.load(B/'early1/n0.npy',mmap_mode='r')[ix]).cuda()
    pred=t.from_numpy(np.load(f/'pred.npy')).cuda()
    x=ref.repeat(len(pred)+1,1,1,1)
    x[:-1,:,:20]=t.where(mask[...,None],pred,ref[:,:20])
    for j in range(14,40):
        s.fwd(x.flatten(0,1),j,40);s.log('read B'+str(j),1+int((j-13)*3.7))
    y=t.stack([s.score(u,last)for u in x]).cpu().numpy()
    err=float(abs(y[-1]-np.load(D/'tail1/scores.npy')[-1]).max());print('replay',err)
    assert np.isfinite(y).all()and err<.002
    np.save(s.out/'y.npy',y);write(s.out/'audit.json',dict(replay=err,prev=sha(f/'done.json')))
if __name__=='__main__':launch(run)

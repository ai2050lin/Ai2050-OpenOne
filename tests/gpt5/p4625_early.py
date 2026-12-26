from p4625_base import *
def features(x,last):
    j=t.arange(len(x),device=x.device)
    end=last-7
    pos=t.arange(s.W,device=x.device)
    mask=(pos>=9)&(pos<=end[:,None])
    avg=(x*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
    return t.stack([avg,x[j,end],x[j,last]],1).cpu().numpy()
@t.no_grad()
def run():
    d=read(Y/'design.json');n=len(d['fit'])*4
    x,last=init(d['fit']+d['test'])
    fs=[]
    for i in range(15):
        if i in [0,8,14]:fs.append(features(x,last))
        if i==8:np.save(s.out/'h8.npy',x.cpu().numpy())
        if i==14:break
        s.fwd(x,i,36);s.log('B'+str(i),4+6*i)
    np.save(s.out/'h14.npy',x.cpu().numpy())
    f=np.stack(fs)
    np.save(s.out/'features.npy',f)
    idx=np.array([i*16+j for i,r in enumerate(panel())if r['gold']==9 for j in range(4)])
    old=np.load(done('capture1')/'inputs.npy',mmap_mode='r')[:3,idx]
    err=float(abs(old-f[:,:n]).max());print('features',err)
    assert err<.002
    write(s.out/'check.json',dict(replay=err))
if __name__=='__main__':launch(run)

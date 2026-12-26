from p4656_early import *
from p4658_base import B as home58,O57,code
def launch58(fn):
    screen.Z=home58
    runjob(fn)
def start58():
    rows=init()
    pred=home58/'forecast.json'
    if s.out.name[1]!='1':
        for k,h in read(pred).items():assert sha(ROOT/k)==h,k
    write(s.out/'phase.json',dict(pred=sha(pred) if pred.exists() else None,code={p.name:sha(p) for p in code.glob('p4658_*.py')}))
    return rows
@t.no_grad()
def run():
    rows=start58()
    x,last,_=tensors(rows)
    span=s.span(rows)
    for layer in range(40):
        if layer in [0,4,8]:
            feats=t.cat([s.pool(x,span)[:,None],select(x,last)],dim=1)
            np.save(s.out/f'h{layer}.npy',arr(feats))
        if layer==4:
            x=x[376:].clone()
            last=last[376:]
            span=span[376:]
        if layer==8:np.save(s.out/'in8.npy',arr(x))
        if layer==13:before=select(x,last)[:,2:]
        s.fwd(x,layer,40)
        if layer==13:
            np.save(s.out/'write.npy',arr(select(x,last)[:,2:]-before))
            np.save(s.out/'in14.npy',arr(x))
        if layer%3==0:s.log('screen B'+str(layer),int((layer+1)*2.4))
    y=arr(s.score(x,last)).reshape(2,-1,2,11)
    assert np.isfinite(y).all()
    np.save(s.out/'scores.npy',y)
    old=np.load(O57/(s.tag[0]+'1/E.npy'),mmap_mode='r')[-816:].reshape(2,204,2,-1)[:,38:132]
    err=float(abs(np.load(s.out/'h0.npy',mmap_mode='r')[:376,0].reshape(old.shape)-old).max())
    assert err<.002
    write(s.out/'errors.json',dict(embedding=err))
    s.log(str(err),99)
if __name__=='__main__':launch58(run)

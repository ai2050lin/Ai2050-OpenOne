from p4656_early import *
from p4657_base import B as H57,O56
def launch57(fn):
    screen.Z=H57;runjob(fn)
def begin57():
    rr=init()
    m=read(H57/'meta.json')
    pred=H57/'forecast.json'
    if s.out.name[1]!='1':
        for f,h in read(pred).items():assert sha(ROOT/f)==h
    write(s.out/'phase.json',dict(pred=sha(pred)if pred.exists() else None,code={p.name:sha(p)for p in Path(__file__).parent.glob('p4657_*.py')}))
    return rr,m,len(m['test'])
def prior(i):
    p=H57/(s.tag[0]+str(i))
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    return p
@t.no_grad()
def run():
    rr,m,n=begin57()
    x,last,im=tensors(rr);ma=s.span(rr)
    np.save(s.out/'E.npy',arr(s.pool(x,ma)))
    for k in range(8):
        s.fwd(x,k,40);s.log('early B%d'%k,(k+1)*11)
    np.save(s.out/'name.npy',arr(s.pool(x,ma)))
    np.save(s.out/'tail.npy',arr(select(x,last)))
    a=x[-4*n:].reshape(-1,2,s.W,s.H)
    mask=t.arange(s.W,device=C)[None,:]<last[-4*n::2,None]-2-t.tensor([int(o['panel']=='plant')for o in m['test']]*2,device=C)[:,None]
    e=float((a[:,0]-a[:,1]).abs().masked_fill(~mask[:,:,None],0).max())
    assert e<.002,e
    np.save(s.out/'in8.npy',arr(x))
    write(s.out/'errors.json',dict(invisible=e))
    s.log(str(e),99)
if __name__=='__main__':launch57(run)

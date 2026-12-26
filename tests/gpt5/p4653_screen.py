from p4651_run import *
from p4653_panel import B as Z
def runjob(fn):
    old.B=Z
    for k,h in read(Z/'seal.json').items():
        if 'model-' not in k:assert sha(ROOT/k)==h,k
    log=s.log
    def monitor(msg,pct):log(msg+' rss/free/commit='+str(mem()),pct)
    s.log=monitor
    old.start(fn)
def init():
    s.init_scores()
    write(s.out/'source.json',{p.name:sha(p)for p in Path(__file__).parent.glob('p4653*.py')})
    return read(Z/(s.tag+'.json'))
@t.no_grad()
def run():
    rr=init()
    x,last=old.inputs([r['ids']for r in rr])
    ma=s.span(rr);ix=t.arange(len(x),device=C)
    def store(j):
        a=t.stack([s.pool(x,ma),x[ix,last]],1)
        assert t.isfinite(a).all()
        np.save(s.out/('h%d.npy'%j),a.cpu().numpy())
    store(0)
    for j in range(40):
        if j==0:
            with s.layers(0)as (l,):
                u=t.zeros(3,1,s.H,device=C);d=t.zeros(3,1,sum(k.out_features for k in triple(l)),device=C)
                assert (block0(l,x[:3],u,d)-s.block(l,x[:3])).abs().max()<.002
        s.fwd(x,j,48)
        if j+1 in (1,4,8,14,20):store(j+1)
        if j%4==0:s.log('screen B%d'%j,int(99*(j+1)/40))
    y=s.score(x,last)
    assert t.isfinite(y).all()
    np.save(s.out/'y.npy',y.cpu().numpy())
if __name__=='__main__':runjob(run)

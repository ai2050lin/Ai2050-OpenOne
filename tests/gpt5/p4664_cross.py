"""Calibrate both models before choosing the color/category factorial."""
from p4664_base import *
from p4664_run import s,t,runner,capture,advance
import sys

@t.no_grad()
def run():
    s.init_scores()
    rows=read(B/(s.tag+'_new.json'))
    n=len(rows)//4
    x,last=runner.inputs([r['ids'] for r in rows])
    if sys.argv[2].endswith('s'):
        for k in range(40):
            s.fwd(x,k,48)
            if k%3==0:s.log('eligibility B'+str(k),2+int(95*(k+1)/40))
        y=s.score(x,last).reshape(2,2,n,11).cpu().numpy()
        assert np.isfinite(y).all()
        np.save(s.out/'y.npy',y)
        return
    matches=read(B/'matches.json')
    idx=t.tensor([[(m['lang']*2+1)*n+j for j in [m['i'],*m['donors']]] for m in matches],device='cuda').T
    mask=s.span(rows)[idx]
    assert (mask[0:1]==mask).all()
    lens=last[idx]
    assert (lens[0:1]==lens).all()
    a=x[idx.flatten()]
    count=len(matches)
    del x
    for k in range(8):
        s.fwd(a,k,48)
    s.log('cross B7',20)
    changed=a[:count].repeat(4,1,1)
    loc=mask[0].repeat(4,1)
    for k in range(8,13):
        with s.layers(k) as (layer,):
            v=capture(layer,a,'v')['v'][count:]
            for i,chunk in enumerate(changed.split(48)):
                sl=slice(48*i,48*(i+1))
                def patch(module,args,z):return t.where(loc[sl,:,None],v[sl],z)
                hook=layer.self_attn.v_proj.register_forward_hook(patch)
                try:chunk.copy_(s.block(layer,chunk))
                finally:hook.remove()
        s.log('cross V B'+str(k),20+3*(k-7))
    z=t.cat([a[:count],changed])
    del a,changed
    for k in range(13,40):
        s.fwd(z,k,48)
        if k%3==0:s.log('cross read B'+str(k),35+int(62*(k-12)/27))
    y=s.score(z,lens.flatten()).reshape(5,count,11).cpu().numpy()
    base=np.load(B/(s.tag[0]+'s')/'y.npy').reshape(-1,11)
    error=float(np.max(abs(y[0]-base[idx[0].cpu().numpy()])))
    write(s.out/'error.json',dict(replay=error))
    assert np.isfinite(y).all() and error<.005
    np.save(s.out/'y.npy',y)

if __name__=='__main__':
    runner.B=B
    seal=B/('screen.json' if sys.argv[2].endswith('s') else 'matched.json')
    for f,h in read(seal).items():
        if 'model-' not in f:assert sha(ROOT/f)==h,f
    runner.start(run)

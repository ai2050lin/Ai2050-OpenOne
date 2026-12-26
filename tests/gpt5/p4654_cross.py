from p4653_learn import *
from p4654_panel import B as D54,O53
import p4653_screen as screen
def launch(fn):
    screen.Z=D54
    for k,h in read(D54/'pred.json').items():assert sha(ROOT/k)==h
    runjob(fn)
def start54():
    rows=init()
    write(s.out/'phase.json',dict(pred=sha(D54/'pred.json'),code={f.name:sha(f)for f in Path(__file__).parent.glob('p4654*.py')}))
    return rows,read(O53/'qualification.json')['dirs']
@t.no_grad()
def run():
    rows,dirs=start54();tag=s.tag[0]
    p=O53/(tag+'3')
    m=np.load(p/'learn.npz');cal=np.load(p/'cal.npz')
    idx=np.array([[o[k]for k in 'abc']for o in dirs])
    assert np.array_equal(m['ii'],idx[:,0])
    n=len(idx);J=np.arange(n);picked=cal['pick']
    # Unedited off-diagonal frames, plus both old questions on every English target for calibration.
    natural=[r for i,r in enumerate(rows)if i%4 in [1,2]]+[rows[i*12+j]for i in idx[:,0]for j in [0,3]]
    test=[rows[i*12+4*l+j]for i in idx.flatten()for l in range(3)for j in [1,2]]
    curve=[rows[i*12+j]for i in idx[:,0]for j in [1,2]]
    raw=natural+test+curve*6
    x,last,im=tensors(raw);y=t.empty_like(x);w=len(natural)
    tok=t.tensor(m['ids'],device=C)
    model=tuple(t.tensor(m[k],device=C)for k in ['e','u','d'])
    s.log('input rows '+str(len(raw)),1)
    with s.layers(0)as (l,):
        for i in range(0,w,48):
            a=slice(i,min(w,i+48));y[a]=s.block(l,x[a])
        off=w
        for count,dose in [(18,cal['doses'][picked])]+[(2,h)for h in cal['doses']]:
            e,u,d=scale(model,dose)
            mp=mapping(im[off:off+n*count],tok,count)
            for i in range(0,n*count,48):
                stop=min(i+48,n*count);a=slice(i+off,stop+off)
                ix=t.arange(i,stop,device=C)//count
                y[a]=block0(l,x[a]+mp[i:stop]@e[ix],u[ix],d[ix])
            off+=n*count
        assert off==len(y)
    del x
    mask=s.span(natural);ix=t.arange(w,device=C)
    for j in range(1,40):
        s.fwd(y,j,48)
        if j in (7,13,19):
            np.save(s.out/('h%d.npy'%(j+1)),arr(t.stack([s.pool(y[:w],mask),y[ix,last[:w]]],1)))
        if j%4==3:s.log('four frames B%d'%j,(j+1)*97//40)
    scores=arr(s.score(y,last))
    assert np.isfinite(scores).all()
    base=scores[:w-2*n];rep=scores[w-2*n:w].reshape(n,2,11)
    edited=scores[w:w+n*18].reshape(n,3,3,2,11)
    dose=scores[w+n*18:].reshape(6,n,2,11)
    old1=O53/(tag+'1')
    oldscore=np.load(old1/'y.npy')[:-2].reshape(-1,3,2,11)
    h=np.load(s.out/'h8.npy')[:len(base)-2,0]
    h0=np.load(old1/'h8.npy')[:-2,0]
    errors=dict(score=float(abs(rep-oldscore[idx[:,0],0]).max()),name=float(abs(h-h0).max()),
       pick=float(abs(edited[:,0,0]-dose[picked,J]).max()))
    np.savez(s.out/'result.npz',base=base,edited=edited,dose=dose,replay=rep)
    write(s.out/'errors.json',errors);s.log(str(errors),99)
    assert max(errors.values())<.002
if __name__=='__main__':launch(run)

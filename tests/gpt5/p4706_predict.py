"""Train on P4705 only, no target group endpoint access. All kernels built from visible prefixes."""
from p4706_panel import *
from p4705_predict import response,solve
def sq(x):return np.sum(x*x,axis=-1,keepdims=True)
def unit(x):return x/np.sqrt(sq(x)).clip(1e-10)
def parts(j,d):
    u=unit(d);b=(j*u).sum(-1,keepdims=True)
    a=b/np.sqrt(sq(d)).clip(1e-10)
    g=(j*d).sum(-1,keepdims=True)/(1+sq(d))
    return dict(d=d,u=u,b=b,a=a,g=g,r=j-b*u,J=j)
def terms(y):return np.column_stack(list(parts(y[:,:11],y[:,-11:]).values()))
def split(y):
    return dict(zip(['d','u','b','a','g','r','J'],np.split(y,[11,22,23,24,25,36],1)))
def forecast(tag,doc,root):
    tr=doc['train'];rows=doc['rows'];both=tr+rows
    y=terms(response(np.load(prev05/tag[0]/'train.npz')))
    fr=np.array([frames.index(v['frame'])for v in both])
    tmpl=y.reshape(32,16,-1).mean(0)[fr]
    pred=dict(mean=np.broadcast_to(y.mean(0),y.shape),frame=tmpl[512:])
    sign=np.array([1 if v['ids'][-11]==v['ids'][v['lo']-4] else -1 for v in both])
    assert all((s>0)==v['chosen'] for s,v in zip(sign,both))
    signmat=sign[:512,None]*sign[None,:]
    for k in [0,8,14]:
        gram=np.load(root/f'g{k}.npy').astype(float)
        name=gram[:4].mean(0)
        g=(name+gram[4]+gram[5:].mean(0))/3
        idx=np.arange(512)^1;pair=np.arange(1024)^1
        m=gram[5:].mean(0)
        diff=m-m[idx]-m[:,pair]+m[idx][:,pair]
        def scaled(x):return x/max(1e-5,np.diag(x).mean())
        base=g+g*g+scaled(diff)
        pred['base'+str(k)]=tmpl[512:]+solve(base,y-tmpl[:512])
        # Primary: shared signed name difference, local paired contrast and quadratic modulation.
        contrast=gram[11:].mean(0)*signmat
        common=scaled(contrast)+scaled(name*signmat)
        h=common+.5*scaled(diff)+.25*scaled(g)+.25*scaled(g*g)+.25*scaled(contrast*g)
        pred['h'+str(k)]=tmpl[512:]+solve(h,y-tmpl[:512])
    assert all(np.isfinite(a).all() for a in pred.values())
    assert not (root/'test.npz').exists()
    np.savez(root/'pred.npz',**pred)
    write(root/'forecast.json',{p.name:sha(p) for p in [root/'pred.npz',*sorted(root.glob('g*.npy'))]})

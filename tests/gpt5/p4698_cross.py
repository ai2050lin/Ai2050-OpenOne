"""Exploratory only: use the second donor to isolate the real 2 x 2 interaction."""
from p4698_score import *
def measure(tag):
    out=R/tag[0];a=np.load(out/'arms.npz');b=np.load(out/'blind.npz')
    def prep(u):return center(u).reshape(56,24,4,11)[:40,:16]
    # i=0,3 receive from j=1,2. i=1,2 receive from j=0,3.
    # Main edges go to the diagonal, alternate ones to the off-diagonal.
    def cross(u,v):
        i=[0,3,1,2]
        return np.stack([u[:,:,i],v[:,:,i]],3).reshape(n,16,2,2,2,11).copy()
    def order(u,v):
        z=cross(u,v)
        z[:,:,:,1]=z[:,:,:,1,::-1].copy()
        return z
    def split(y):
        m=y.mean((3,4),keepdims=True)
        r=y.mean(4,keepdims=True)-m;d=y.mean(3,keepdims=True)-m
        return {k:np.broadcast_to(v,y.shape) for k,v in zip(('mean','receiver','donor','interaction'),(m,r,d,y-m-r-d))}
    nat=prep(a['base']);don=nat[:,:,[1,2,0,3]].reshape(n,16,2,1,2,11)
    x=nat[:,:,[0,3,1,2]].reshape(n,16,2,2,1,11)
    full=order(prep(a['dynamic']),prep(a['alt']))
    pred=order(prep(b['joint']),prep(b['alt']))
    h=prep(b['jointBase'])[:,:,[1,2,0,3]].reshape(n,16,2,1,2,11)
    split0=split(full);real=split(full-don);model=split(pred-h)
    assert abs(model['interaction']).max()<1e-7
    def energy(z):return np.square(z).reshape(n,-1).sum(1)
    def ratio(u,v):return ci((wgt@energy(u))/(wgt@energy(v)))
    def metrics(key):
        m=real[key];p=model[key]
        return dict(full=ratio(split0[key],full),correction=ratio(m,full-don),MSEratio=ratio(p-m,m),
                    stable=ratio(np.broadcast_to(m.mean(1,keepdims=True),m.shape),m))
    # Suppressing interaction algebraically is diagnostic, not another transformer pass.
    without=full-real['interaction']
    weak=np.broadcast_to((np.sort(don,-1)[...,-1]-np.sort(don,-1)[...,-2]<=1),full.shape[:-1])
    third=(x.argmax(-1)!=don.argmax(-1))&(full.argmax(-1)!=x.argmax(-1))&(full.argmax(-1)!=don.argmax(-1))
    change=full.argmax(-1)!=without.argmax(-1)
    def count(mask):return [int((change&mask).sum()),int(mask.sum())]
    diag=dict(byPart={k:metrics(k)for k in real},all=count(np.ones_like(change)),low=count(weak),third=count(weak&third))
    assert np.allclose(sum(v['correction'][0]for v in diag['byPart'].values()),1.)
    write(R/f'{tag}_cross.json',diag)
    print(tag,diag['all'],diag['low'],diag['third'],[(k,round(s['correction'][0],4),round(s['stable'][0],3))for k,s in diag['byPart'].items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:measure(tag)

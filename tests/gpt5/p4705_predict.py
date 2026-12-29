"""Only the training endpoints and P4704 early-state Grams are available when make() runs."""
from p4705_panel import *
n=512
def response(a,h=1):
    d=center(a['goal']-a['base'])
    js=[center(a[k+'p'+str(h)]-a[k+'m'+str(h)])/(.2 if h==1 else .5)for k in ['S','U']]
    def gain(v):return (d*v).sum(-1,keepdims=True)/((d*d).sum(-1,keepdims=True)+1)
    return np.column_stack(js+[gain(v)for v in js]+[d])
def kernels(tag,k,ids):
    gram=np.load(prev04/tag[0]/f'gram{k}.npy',mmap_mode='r')
    def mean(lo,hi):return sum(w[np.ix_(ids[:n],ids)].astype(float)for w in gram[lo:hi])/(hi-lo)
    g=(mean(0,4)+mean(4,5)+mean(5,11))/3
    a=mean(5,11)
    pair=a+a[np.arange(n)^1][:,np.arange(2*n)^1]-a[np.arange(n)^1]-a[:,np.arange(2*n)^1]
    # Scale the paired feature with training diagonal only.
    return g+g*g+pair/max(.00001,np.diag(pair).mean())
def solve(g,y):
    g=g-g[:,:n].mean(1,keepdims=True)
    g-=g.mean(0)
    return y.mean(0)+g[:,n:].T@np.linalg.solve(g[:,:n]+.05*np.eye(n),y-y.mean(0))
def make(tag,root,doc):
    # Labels contain signed eleven-colour responses, regularised gains and total cue change.
    y=response(dict(np.load(root/'train.npz')))
    ids=np.array([r['index']for r in doc['rows']])
    template=np.tile(y.reshape(32,16,-1).mean(0),(32,1))
    pre={'frame':template,'zero':np.zeros_like(y),'mean':np.broadcast_to(y.mean(0),y.shape)}
    for k in (0,8,14):
        g=kernels(tag,k,ids)
        pre['raw'+str(k)]=solve(g,y)
        pre['h'+str(k)]=template+solve(g,y-template)
    return pre
def freeze(tag,root,doc):
    assert not (root/'test.npz').exists()
    out=make(tag,root,doc)
    np.savez(root/'pred.npz',**out)
    write(root/'forecast.json',{f:sha(root/f) for f in ('train.npz','pred.npz')})

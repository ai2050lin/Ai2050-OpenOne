"""Local NumPy verification on retained endpoint vectors, including both seed conditions."""
from p4655_score import *
def run(tag):
    p=B/(tag[0]+'2');h=np.load(p/'local.npz')
    layers={}
    for file in sorted(p.glob('local[0-9]*.npz')):
        k=int(file.stem[5:]);x=np.load(file)
        g,a,b,c,e,u,r,s=[x[j].astype('d') for j in ['g','att','gate','up','ca','cm','ra','rm']]
        z=g+r*(a+e)+s*(b+c+u)
        def pair(v):return v.reshape(2,N,2,2,-1)
        def diff(v):return pair(v)[:,:,:,0]-pair(v)[:,:,:,1]
        delta=diff(normalized(z))
        actual=(delta**2).sum(-1)/2
        radius=np.linalg.norm(z,axis=-1,keepdims=True)
        scale=r.copy()
        rr=pair(scale).mean(-2);ss=pair(s).mean(-2)
        terms=[diff(g/radius),rr*diff(a/radius),ss*diff(b/radius),ss*diff(c/radius),
               diff(r*a/radius)-rr*diff(a/radius)+diff(s*(b+c)/radius)-ss*diff((b+c)/radius),
               diff(r*e/radius),diff(s*u/radius)]
        angle=np.stack([.5*(v*delta).sum(-1)for v in terms],-1)
        raw=np.square(diff(z)).sum(-1)
        gram=h['gram'][k].sum((-1,-2))
        values=[float(abs(actual-h['distance'][k]).max()),float(abs(angle-h['angular'][k]).max()),
             float(abs(raw-gram).max()/raw.max())]
        assert max(values)<.0001
        layers[k]=values
    assert len(layers)==12
    write(B/(tag+'_check.json'),layers)
    print(tag,np.max(list(layers.values()),0))
if __name__=='__main__':
    for t in tags:run(t)

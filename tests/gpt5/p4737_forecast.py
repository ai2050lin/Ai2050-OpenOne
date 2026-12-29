"""Training fold calibration, fixed coverage on unlabelled prompt batches."""
from p4737_panel import *
def metrics(T,g,u,j):
    # B32 (B24) raw projection followed by attention, MLP and attention.
    terms=np.moveaxis(T[-2:,:,0,:,3+j].reshape(4,-1)[:3],0,-1)
    x=u[:,3+j]*g
    r=x-terms.sum(1)
    mag=abs(r)+abs(terms).sum(1)
    return np.c_[r,terms,1-abs(x)/np.maximum(mag,1e-12),r*x<0]
def kernel(x,y):
    mu=x.mean(1,keepdims=True)
    def norm(h):
        h=h-mu;return h/np.maximum(np.linalg.norm(h,axis=-1,keepdims=True),1e-12)
    a,b,c=norm(y)@norm(x).transpose(0,2,1)
    return (a+b+c+a*b)/4
def krr(x,y,q):
    mean=y.mean(0)
    return mean+kernel(x,q)@np.linalg.solve(kernel(x,x)+.5*np.eye(len(y)),y-mean)
def train(tag):
    d=old36/tag;u=np.load(d/'map.npz');m=read(d/'meta.json');j=m['unit']
    L=np.load(d/'scores.npz')['logits'].astype(float)
    g=u['gu'][0].astype(float);up=g[:,3+j]
    z=u['z'][0,:,j]
    J=(L[-3]-L[-4])/(.5*m['scale'])
    Y=L[0]-L[read(d/'arms.json').index('zero')]
    r=metrics(u['T'].astype(float),u['rms'][0,:,0],g,j)
    return np.c_[z,up,J,Y,abs(up)<=m['near'],r][:960],m
def calibrate(tag,fs):
    y,m=train(tag);d=old36/tag
    f=np.load(d/'forecast.npz');out={'trainMean':y.mean(0)}
    for k,test in fs.items():
        x=f['hs'+str(k)][:,:960].astype(float)
        out['p'+str(k)]=krr(x,y,test.astype(float))
        if k!=14:continue
        fold=np.arange(960)//3%5
        oof=np.zeros_like(y)
        for l in range(5):
            b=fold==l
            oof[b]=krr(x[:,~b],y[~b],x[:,b])
        out['oof']=oof
    def joint(v,j=None):
        return dose(v[:,0],v[:,2:13] if j is None else j,v[:,13:24],m)
    # OOF risk -> shrink factors fitted against natural z within each quartile
    o=out['oof'];v=out['p14'];q=np.quantile(o[:,24],[.25,.5,.75])
    weights=[]
    for b in range(4):
        mask=np.searchsorted(q,o[:,24])==b
        a=joint(o)[mask];z=y[mask,0]
        weights.append(float(np.clip(a@z/max(a@a,1e-10),0,1)))
    out['quantiles']=q;out['shrink']=np.array(weights)
    keep=np.ones(len(v),bool);control=keep.copy()
    for k in range(2):
        ix=np.arange(k,576,2);keep[ix[np.argsort(v[ix,24])[-72:]]]=False
        control[ix[np.random.default_rng(4737+k).permutation(288)[:72]]]=False
    val=joint(v);w=np.array(weights)[np.searchsorted(q,v[:,24])]
    out.update(keep=keep,randomKeep=control,raw=val,fixed=dose(v[:,0],out['trainMean'][2:13],v[:,13:24],m),
               safe=w*keep*val,skip=keep*val,random=control*w*val,shrunk=w*val)
    return out,m

"""All training outputs and thresholds are derived from the first 1280 P4735 rows."""
from p4736_panel import *
def center(x):return x-x.mean(-1,keepdims=True)
def prep(tag):
    d=old35/tag;u=np.load(d/'map.npz');a=read(d/'arms.json')
    j=2 if tag=='glm'else 0
    L=np.load(d/'scores.npz')['logits'][:,:1280].astype(float)
    def get(n):return L[a.index(n)]
    scale=float(u['scale'])/np.linalg.norm(u['W'][:,j].astype(float))
    g=u['gu'][0,:1280,j+3].astype(float)
    y=get('natural')-get('x0')
    J=(get('x0.25')-get('x-0.25'))/(.5*scale)
    z=u['z'][0,:1280,j].astype(float)
    targets=np.c_[z,g,J,y]
    if tag=='glm':
        A=np.load(d/'factor.npz')['logits'].astype(float)
        diff=A[63,:,:1280]-A[55,:,:1280]
        targets=np.c_[targets,diff[1]-diff[0],diff[3]-diff[2]]
    return targets,dict(unit=j,scale=scale,near=float(np.quantile(abs(g),.25)),cap=float(np.quantile(abs(z),.99)),reg=float(np.median((center(J)**2).sum(1))*.25))
def fit(tag,test):
    y,meta=prep(tag)
    f=np.load(old35/tag/'forecast.npz')
    out={'mean':y.mean(0)}
    for k in (0,8,14):
        tr=f['hs'+str(k)][:,:1280].astype(float)
        h=np.concatenate([tr,test[k]],1);h-=tr.mean(1,keepdims=True)
        h/=np.maximum(np.linalg.norm(h,axis=-1,keepdims=True),1e-12)
        a,r,l=h@h[:,:1280].transpose(0,2,1)
        K=(a+r+l+a*r)/4
        out['p'+str(k)]=y.mean(0)+K[1280:]@np.linalg.solve(K[:1280]+.5*np.eye(1280),y-y.mean(0))
    return out,meta
def dose(z,J,Y,meta):
    J=center(J);Y=center(Y)
    q=((Y*J).sum(-1)+meta['reg']*z)/((J*J).sum(-1)+meta['reg'])
    return np.clip(q,-meta['cap'],meta['cap'])

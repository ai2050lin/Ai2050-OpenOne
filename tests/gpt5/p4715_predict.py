"""No access to test outputs. Fit by training-only double centering."""
from p4715_panel import *
import torch as t
from p4709_predict import lock
methods=['names','e0','h8','h14']
tasks=['direction','gain','curvature','slope']
def components(z):
    # arrays: pair,order,donor,dose,color. Center color logits first.
    a=z.astype(float)
    a=a-a.mean(-1,keepdims=True)
    g=a[...,3,:]-a[...,1,:]
    c=4*(a[...,3,:]+a[...,1,:]-2*a[...,2,:])
    gain=np.linalg.norm(g,axis=-1,keepdims=True)
    return dict(direction=g/np.maximum(1.e-12,gain),gain=gain,curvature=c,slope=g)
def kernels(x):
    # Input layout: (pair,order,query,word,hidden), AB in physical order
    x=x[:N*8,-17:].reshape(2*N,2,2,17,-1)
    def gram(a):
        a=t.nn.functional.normalize(a,dim=-1).permute(1,0,2).contiguous()
        return a[:,:N]@a.transpose(1,2)
    a=gram(x[:,:,0,3]);b=gram(x[:,:,0,8])
    h=gram(x[:,:,0,8]-x[:,:,0,3])
    mid=(x[:,:,0,-2:]+x[:,:,1,-2:])*.5
    diff=x[:,:,0,-2:]-x[:,:,1,-2:]
    k=gram(mid[:,:,0]);q=gram(mid[:,:,1]);dk=gram(diff[:,:,0]);dq=gram(diff[:,:,1])
    u=(a+b)/2
    blend=(u+h+k+q+dk+dq+h*dk+u*dq)/8
    return np.stack([u.cpu().numpy(),blend.cpu().numpy()])
def fit(mat,obs):
    # same order and donor for each regression. intercept not penalized.
    z=[]
    for r,k in enumerate(mat.astype(float)):
        train=obs[:,r].reshape(N,-1)
        mu=k[:,:N].mean(1,keepdims=True)
        x=k-mu
        x=x-x.mean(0)
        w=np.linalg.solve(x[:,:N]+np.eye(N)*.08,train-train.mean(0))
        z.append((train.mean(0)+x[:,N:].T@w).reshape(obs[:,r].shape))
    return np.stack(z,1)
def seal15(folder,features,raw):
    targets=components(raw['grid'])
    data={**features}
    for key,y in targets.items():
        data[key]=np.stack([fit(k,y)for k in (features['e0'][0],features['e0'][1],features['h8'][1],features['h14'][1])])
        data[key+'Mean']=y.mean(0)
    lock(folder,'forecast',data,[folder/'train.npz',folder/'plan.json'])

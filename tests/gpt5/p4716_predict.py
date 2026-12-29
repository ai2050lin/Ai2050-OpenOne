"""Training labels come only from B14-25 interventions on the old AB frame."""
from p4715_predict import kernels,fit,tasks,lock,t
from p4716_panel import *
methods=['names','e0','h8','h14','shared14']
steps=np.array([.125,.25,.5])
def contrasts(d):
    y=d['grid'].astype(float)
    y-=y.mean(-1,keepdims=True)
    h=steps[:,None]
    g=(y[...,1,:]-y[...,0,:])/(2*h)
    m=d['mid'].astype(float)
    m-=m.mean(-1,keepdims=True)
    c=(y[...,1,:]+y[...,0,:]-2*m[:,:,None,None])/h**2
    b=np.linalg.norm(g,axis=-1,keepdims=True)
    return dict(direction=g/np.maximum(b,1e-12),gain=b,curvature=c,slope=g)
def split(x):
    # first 336 rows AB, then 656 XY. Align positive with the first mentioned item.
    a=x[336:-16].reshape(N,2,2,2,*x.shape[1:])
    for j in range(2):
        recv=a[:,:,j]
        if j:recv=recv.flip(2)
        z=x[-16:].reshape(4,2,2,*x.shape[1:])[:,j]
        if j:z=z.flip(1)
        yield t.cat([x[:320],recv.flatten(0,2)]),t.cat([x[320:336:4],x[321:336:4],z[:,0],z[:,1]])
def early(x):
    a=[]
    for recv,don in split(x):
        v=don[:,-2:].reshape(2,2,4,2,-1)
        delta=t.nn.functional.normalize(v[:,0]-v[:,1],dim=-1)
        sim=t.einsum('idh,jdh->ij',delta[1],delta[0])/2
        a.append((kernels(recv),t.softmax(sim*4,dim=1).cpu().numpy()))
    return [np.stack(z)for z in zip(*a)]
def forecast(path,fields,d):
    data={k+str(j):v for k,z in fields.items() for j,v in enumerate(z)}
    for key,tgt in contrasts(d).items():
        all_pred=[]
        for name in methods:
            preds=[]
            z,w=fields[dict(names='e0',shared14='h14').get(name,name)]
            for swap in (0,1):
                # each old donor endpoint regressed separately, then averaged by a fixed source kernel
                r=fit(z[swap,int(name!='names')],tgt)
                mixing=w[swap] if name not in ('names','shared14') else np.ones((4,4))/4
                p=np.einsum('ij,nrjhc->nrihc',mixing,r)
                if swap and key in ('direction','slope'):p=-p
                preds.append(p)
            all_pred.append(np.stack(preds,axis=2))
        data[key]=np.stack(all_pred)
    lock(path,'forecast',data,[path/'train.npz',path/'plan.json'])

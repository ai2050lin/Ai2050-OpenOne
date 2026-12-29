"""Predictions sealed before B14. Each output contains 11 signed components and a separate norm estimate."""
from p4718_panel import *
from p4717_predict import response,fit,kernels,t,lock
methods=['mean','names','embed','h8','h14','wrong','noReceiver']
def extract(x):
    a=x[:344];b=x[344:1312]
    recv=np.stack([kernels(t.cat([a[:320],b[k:k+320]])) for k in (0,328,648)])
    z=t.cat([a[320:],b[320:328]]).reshape(4,4,2,x.shape[1],-1)
    f=z[:,:,0,[-14,-9]];d=z[:,:,0,-2:]-z[:,:,1,-2:]
    def gram(v):
        h=t.nn.functional.normalize((v-v.mean(1,keepdim=True)).reshape(16,2,-1).double(),dim=-1)
        return (t.einsum('ipd,jpd->ij',h,h)/2).cpu().numpy()
    a=gram(f)
    return recv,np.stack([a,(a+gram(d))*.5])
def predict(path,tag,F):
    source=p17/'cross'/tag[0]/'frame0.npz'
    with np.load(source) as z:
        c=response(z['common'])[:,:,:,None]
        y=np.stack([response(z[k])-c for k in ('V','QK')],-2).reshape(N,2,12,2,11)
        y=np.concatenate([y,np.linalg.norm(y,axis=-1,keepdims=True)],-1)
    ans=[];ws=[]
    for met in methods:
        key=dict(names='embed',mean='embed',wrong='h14',noReceiver='h14').get(met,met)
        recv,don=F[key];i=int(met!='names')
        k=don[i];w=k[12:,:12]@np.linalg.inv(k[:12,:12]+.25*np.eye(12))
        if met=='wrong':w=np.roll(w,1,0)
        if met=='mean':w=w*0
        mu=y.mean(2,keepdims=True)
        rows=[]
        for j in range(3):
            a=fit(recv[j,i],y) if met not in ['mean','noReceiver'] else np.broadcast_to(y.mean(0),y.shape)
            b=a.mean(2,keepdims=True)
            out=b+np.einsum('dk,irkpc->irdpc',w,a-b)
            out[...,11]=np.maximum(out[...,11],0)
            rows.append(out)
        ans.append(rows);ws.append(w)
    data={k+str(j):z for k,v in F.items()for j,z in enumerate(v)}
    data.update(pred=np.array(ans),weights=np.array(ws))
    write(path/'source.json',dict(path=str(source),sha=sha(source),methods=methods))
    lock(path,'forecast',data,[path/'plan.json',path/'source.json'])

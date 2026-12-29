from p4717_panel import *
from p4715_predict import t,kernels,fit,lock
methods=['word','embed','h8','h14','raw14','shift','zero']
def features(x):
    ans=[]
    for k in range(2):
        b=x[336+344*k:336+344*(k+1)]
        recv=kernels(t.cat((x[:320],b[:320])))
        a=t.cat((x[320:336:4],x[321:336:4])).reshape(2,4,17+x.shape[1]-17,-1).transpose(0,1)
        don=t.cat([a,b[320:].reshape(12,2,x.shape[1],-1)]).reshape(4,4,2,x.shape[1],-1)
        f=don[:,:,0,[-14,-9]];u=don[:,:,0,-2:]-don[:,:,1,-2:]
        def norm(v):return t.nn.functional.normalize(v.double(),dim=-1)
        def gram(v):
            v=norm(v-v.mean(1,keepdim=True))
            return t.einsum('gipd,jpd->gij',v,v[0])/v.shape[2]
        A=gram(f);B=gram(u)
        U=norm(u)
        base=t.softmax(4*t.einsum('gipd,jpd->gij',U[1:],U[0])/2,dim=-1)
        ans.append((recv,t.stack([A,(A+B)*.5]).cpu().numpy(),base.cpu().numpy()))
    return [np.stack(v)for v in zip(*ans)]
def response(y):
    z=y.astype(float)
    z=z-z.mean(-1,keepdims=True)
    return (z[...,1,:]-z[...,0,:])*2
def predict(path,tag,F):
    source=p16/'cross'/tag[0]/'train.npz'
    y=response(np.load(source)['grid'][:,:,:,1])
    y=y-y.mean(2,keepdims=True)
    data={k+str(j):a for k,v in F.items() for j,a in enumerate(v)}
    Z=[];Ws=[]
    for m in methods:
        rec,don,base=F[dict(word='embed',raw14='h14',shift='h14',zero='h14').get(m,m)]
        vals=[];weights=[]
        for k in range(2):
            i=int(m!='word')
            a=fit(rec[k,i],y)
            K=don[k,i]
            w=K[1:]@np.linalg.inv(K[0]+.25*np.eye(4))
            if m=='raw14':w=base[k]
            if m=='shift':w=np.roll(w,1,axis=1)
            if m=='zero':w=np.zeros_like(w)
            weights.append(w)
            vals.append(np.einsum('buv,nrvc->nrbuc',w,a))
        Z.append(vals);Ws.append(weights)
    data.update(pred=np.array(Z),weights=np.array(Ws))
    write(path/'source.json',dict(path=str(source),sha=sha(source)))
    lock(path,'forecast',data,[path/'plan.json',path/'source.json'])

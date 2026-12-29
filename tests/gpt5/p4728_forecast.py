"""Only training responses from P4727 are read here. Output matrices in native probe coordinates."""
from p4728_panel import *
from p4727_basis import frame
words=[*range(11),13,14,15,16]
def center(y):return y-y.mean(-1,keepdims=True)
def unit(y):return y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-12)
def shape(H):
    return H/np.maximum(H.trace(axis1=-2,axis2=-1)[...,None,None],1e-24)
def psd(H):
    s,U=np.linalg.eigh((H+H.swapaxes(-1,-2))*.5)
    return shape((U*np.maximum(s[...,None,:],1e-7))@U.swapaxes(-1,-2))
def delta(E):
    g=(E[...,1]-E[...,0])/(E.sum(-1)+1e-25)
    return g[...,1]-g[...,0]
def metrics(x,off,ab,nat,length):
    # current, frozen penultimate MLP, natural KO, natural. [pair,form,side,question]
    def y(a):
        a=np.moveaxis((a[1:9:2]-a[2:9:2])*.5,0,1)
        return center(a[...,words]).reshape(-1,2,2,2,4,15)
    def stats(v):
        e=(v*v).sum(-1).sum(2)
        e1=e[...,:2];e2=e[...,2:]
        u=((v[...,:2,:11].mean(-1)-v[...,:2,11:].mean(-1))**2).sum(2)*(44/15)
        q=(u[...,1]-u[...,0])/(e1.sum(-1)+1e-25)
        return delta(e1)-delta(e2),q[...,1]-q[...,0]
    v=y(x);H=v@v.swapaxes(-1,-2)
    ln=length.reshape(-1,1,1,1)
    lg=np.log(H.trace(axis1=-2,axis2=-1)/ln**2+1e-24)
    def diff(a):
        a=a.reshape(-1,2,2,2,17)
        return center((a[:,:,0,0,:11]-a[:,:,1,0,:11])*.5)
    b=diff(nat);u=diff(ab)
    dot=((b-u)*b).sum(-1);den=(b*b).sum(-1)
    # bounded symmetric projection for pairwise forecasts
    h=2*dot/(den+(u*u).sum(-1)+1e-15)
    T,attr=stats(v);T0,_=stats(y(off))
    return dict(H=shape(H),logScale=lg,roles=np.stack([T,T-T0,h,attr],-1),projection=np.stack([dot,den],-1),b=b,loss=b-u)
def targets(tag):
    d=prev27/tag
    z=np.load(d/'joint.npy').astype(float)
    l=np.load(d/'source.npz')['length'].astype(float)
    return metrics(z[0],z[2],np.load(d/'ablation.npy')[5].astype(float),np.load(d/'base.npy')[:2000].astype(float),l)
def fixed(tag):
    a=np.load(prev27/tag/'source.npz')
    A=frame(a['G'].astype(float),a['d'].astype(float))
    U=np.linalg.qr(np.stack([np.linalg.svd(A[:,j],full_matrices=False)[2][0]for j in range(4)]).T)[0].T
    V=np.linalg.qr(np.random.default_rng(4728).normal(size=(A.shape[2],4)))[0].T
    return np.concatenate([U,V])*np.median(a['length'])
def fit(tag,doc,folder):
    n=250
    train=targets(tag)
    keys=['H','logScale','roles']
    Y=np.concatenate([train[k].reshape(n,-1)for k in keys],-1)
    mean=Y.mean(0);res=Y-mean
    order=np.asarray(doc['indices'])
    count=len(order)//8
    out={}
    def put(name,x):
        i=0
        for k in keys:
            sz=train[k][0].size
            a=x[:,i:i+sz].reshape(count,*train[k].shape[1:])
            out[name+'_'+k]=psd(a)if k=='H'else a
            i+=sz
    put('constant',np.broadcast_to(mean,(count,len(mean))))
    typ=np.arange(count)%4<2
    put('relation',np.where(typ[:,None],Y[:122].mean(0),Y[122:].mean(0)))
    def fitkernel(k,K):
        K=K.astype(float);put(k,mean+K[n:]@np.linalg.solve(K[:n]+.75*np.eye(n),res))
    def kernel(x):
        x=x.reshape(n+count,-1)
        z=unit(x-x[:n].mean(0))
        return (z@z[:n].T).astype(float)
    def scalar(x):
        a=x.reshape(n+count,-1).astype(float)
        a=(a-a[:n].mean(0))/np.maximum(a[:n].std(0),.0001)
        diff=a[:,None]-a[None,:n]
        return np.exp(-np.mean(diff*diff,axis=-1)*.25)
    rows=doc['train']+[doc['rows'][j]for j in order]
    fs=[]
    for i in range(0,len(rows),8):
        f=[]
        for j in [0,4]:
            u,v=[r['ids'][r['lo']:r['end']]for r in [rows[i+j],rows[i+j+2]]]
            f.extend([len(u),len(v),len(set(u)&set(v)),len(set(u)&set(v))/len(set(u)|set(v)),u[0]==v[0],u[-1]==v[-1]])
        fs.append(f)
    L=scalar(np.array(fs));fitkernel('lex',L)
    for k in [0,8,14]:
        features=[];ss=[];sci=[]
        with np.load(folder/f'early{k}.npz')as f:
            for keyname in ['pool','end']+(['tail']if k else []):
                a=f[keyname]
                # unique rows are ordered test first then training
                b=np.concatenate([a[4096:],a[order]]).reshape(-1,2,2,2,a.shape[-1])
                c=b-b[:n].mean((0,1,2),keepdims=True)
                u,v=c[:,:,0],c[:,:,1]
                r=unit(u);s=unit(v)
                ss.extend([(r*s).sum(-1),np.log(np.linalg.norm(u-v,axis=-1)+1e-12)])
                for data in [u+v,u-v]:
                    features.append(kernel(data));sci.append(kernel(data[:,0]))
        K=np.mean(features,axis=0);K0=np.mean(sci,axis=0)
        dist=scalar(np.stack(ss,-1))
        fitkernel('h'+str(k),.55*K+.25*dist+.20*K*K)
        fitkernel('sci'+str(k),.75*K0+.25*K0*K0)
        fitkernel('dist'+str(k),dist)
    np.savez(folder/'forecast.npz',**out)
    write(folder/'prediction.json',dict(time=time.strftime('%F %T'),cutoff=14,hashes={f.name:sha(f)for f in folder.glob('*.npz')}))

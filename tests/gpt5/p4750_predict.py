import numpy as np
def unit(q):return q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-8)
def join(p,v):
    # n x window x head x position, V grouped by KV head
    n,l,h,w=p.shape
    return np.einsum('nlgrw,nlgwd->nlgrd',p.reshape(n,l,v.shape[2],-1,w),v).reshape(n,l,h,-1)
def effects(y):
    return np.stack([y[:,1]-y[:,0],y[:,2]-y[:,0],y[:,3]-y[:,2]-y[:,1]+y[:,0]],2)
def targets(y):
    f=effects(y[...,:11]).transpose(1,0,2,3)
    return f-f.mean(-1,keepdims=True)
def fit_predict(train,ev,d):
    # Paired input order is (recipient, other plant with same name type).
    n=len(train[0]);m=len(ev[0]);idx=np.arange(m+n)^2
    kernels=[]
    for u,v in zip(train,ev):
        x=np.concatenate([u,v]).astype('d')
        x=x-x[:n].mean(0)
        def gram(y):
            y=unit(y);return y@y[:n].T
        g=gram(x)
        kernels.append((g+g[idx,:][:,idx[:n]]+gram(x[idx]-x))/3)
    y=targets(np.load(d/'train.npz')['logits'].reshape(2,5,n,15))
    with np.load(d/'trainMark.npz')as f:
        labels={'a':f['a'],'v':f['v'],'j':join(f['a'],f['v']),'out':y}
    pred={}
    for key,g in [('zero',None),('mean',None),('len',kernels[2]),('emb',kernels[0]),('h8',kernels[1]),('joint',(kernels[0]+kernels[1]+kernels[0]*kernels[1])/3)]:
        if g is not None:w=np.linalg.solve(g[:n]+.6*np.eye(n),g[n:].T).T.astype('f')
        for a,x in labels.items():
            mu=x.mean(0,keepdims=True)
            z=np.zeros((m,*x.shape[1:]),dtype='f')
            if key!='zero':z+=mu
            if g is not None:z+=(w@(x-mu).reshape(n,-1)).reshape(z.shape)
            pred[key+'_'+a]=z
    np.savez(d/'forecast.npz',**pred)

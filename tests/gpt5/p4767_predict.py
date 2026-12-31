from p4767_panel import *
def design(d):
    rr=read(R/'rows.json')
    ids=np.array([i for split in [True,False]for i,r in enumerate(rr)if r['train']==split])
    return [rr[i]for i in ids],[d['seq'][i]for i in ids],ids
D=768
arms=['clean','replay','off','control','only4790off','only5099off','restore','mean','emb','hs8','hs14','head','peer','joint','up','gate','both','predicted','mlp','mlpPeer','mlpRestore','headRestore','energy']
def simple(seq):
    return np.array([[int(a[-1]==b[-1])+int(a[-2:]==b[-2:])+np.exp(-abs(len(a)-len(b))/3) for b in seq[:D]]for a in seq],float)/3
def kernels(features,seq):
    yield simple(seq)
    for f in features:
        k=0
        for block in f:
            z=block.astype('float32');z-=z[:D].mean(0)
            z/=np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-8)
            k=k+z@z[:D].T/len(f)
        yield k
def fit(features,seq,out):
    # fixed kernel ridge, no future features. Resample entire continuations from training neighbors separately.
    Y=np.c_[out['gate'],out['up'],out['z'],out['gap'],out['sp'],out['number']]
    train=Y.astype(float);mu=train.mean(0)
    values=[];near=[];winners=[];aff=[]
    words,v=np.unique(out['ids'][:,0],return_inverse=True)
    for k in kernels(features,seq):
        v1=k[D:].astype(float)
        A=np.linalg.solve(k[:D].astype(float)+.12*np.eye(D),v1.T).T
        values.append(mu+A@(train-mu));near.append(v1.argmax(1))
        agg=np.eye(len(words))[v];winners.append(words[(agg.mean(0)+A@(agg-agg.mean(0))).argmax(1)])
        aff.append(A)
    return dict(pred=np.stack(values),near=np.stack(near),winner=np.stack(winners),weights=np.stack(aff),mean=mu)
def select(trace,train):
    # Private to discovery. Rank by mean absolute projection on z's gate/up derivative without rescaling.
    g=train['gate'];u=train['up'];sig=1/(1+np.exp(-g))
    deriv=np.c_[u*sig*(1+g*(1-sig)),g*sig]*trace['scale']
    rank={}
    for kind in ['heads','mlps']:
        a=trace[kind]
        jac=(a[:,:,:,0:2]*deriv[:,None,None,0:2]+a[:,:,:,2:]*deriv[:,None,None,2:])
        strength=np.mean(np.abs(jac),axis=(0,3));strength[:24]=0
        j,h=map(int,np.unravel_index(strength.argmax(),strength.shape))
        r=trace[kind+'Norm'].mean(0)
        if kind=='heads':
            diff=abs(r[j]-r[j,h]);diff[h]=np.inf;peer=int(diff.argmin())
        else:
            diff=abs(r[:,0]-r[j,0]);diff[:24]=np.inf;diff[j]=np.inf;peer=int(diff.argmin())
        rank[kind]=[j,h,peer,float(strength[j,h]),float(r[j,h]),float(r[j,peer]if kind=='heads'else r[peer,0])]
    return rank

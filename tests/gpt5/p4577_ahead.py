"""Ahead-of-intervention forecasting. Use clean upstream features exclusively at test time."""
from p4577_paths import *
TRAIN=568
def observe(f):
    h=readh(f)[:,0]
    last=h[np.arange(len(h)),length-1]
    whole=(h*mask[...,None]).sum(1)
    q=(np.load(D77/f'query_{f}.npy').astype('u4')<<16).view('f4')
    return np.stack([whole-last,last,whole,q[:,0],q[:,1]],axis=1)
def target(f):
    y=center11(scores(f))
    r=y[:,0]-y[:,0,:1]
    return np.stack([y[:,1,0]-y[:,0,0],r[:,ii['KV']],r[:,ii['K']],r[:,ii['V']],r[:,ii['A']],y[:,1,0]],1)
def forecast():
    ensure()
    # Standardize features with training means. No label or response of a new plant enters the predictor.
    inputs=np.load(A/'input.npz')
    z=[observe(j)for j in range(2)]
    extra=np.stack([inputs['emb'],inputs['pred']],1)
    z=[np.concatenate([a,extra],1)for a in z]
    allscores=[]
    for source in [0,1]:
        train=target(source)[:TRAIN].reshape(TRAIN,-1)
        mu=train.mean(0)
        features=np.concatenate([z[source][:TRAIN],z[0][TRAIN:],z[1][TRAIN:]],0)
        features-=features[:TRAIN].mean(0)
        features/=np.linalg.norm(features,axis=-1,keepdims=True).clip(min=1.e-8)
        a,b0,c,q0,q1,e,p=[x.astype('f8')@x[:TRAIN].astype('f8').T for x in features.transpose(1,0,2)]
        f=np.tile(np.arange(4),N)
        def shared(v):return np.r_[v[:TRAIN],v[TRAIN:],v[TRAIN:]]
        l=shared(length)
        f=shared(f)
        cat=(l[:,None]==l[None,:TRAIN])&(f[:,None]==f[None,:TRAIN])
        kernels=dict(mean=np.zeros_like(a),lenForm=cat.astype(float),embedding=e,inputPrediction=p,last=b0,nameSum=c,
           pieces=(a+b0)/2,piecesX=(a+b0+a*b0)/3,newline=q0,final=q1,queries=(q0+q1)/2,queriesX=(q0+q1+q0*q1)/3,
           nameQuery=(c+q0+q1)/3,nameQueryX=(c+q0+q1+c*q0+c*q1+q0*q1)/6)
        guesses=[]
        for method,k in kernels.items():
            coeff=la.solve(k[:TRAIN]+np.eye(TRAIN),train-mu,assume_a='pos',check_finite=False)
            val=k[TRAIN:]@coeff+mu
            guesses.append(val.reshape(2,-1,6,11))
        allscores.append(np.stack(guesses,2))
        print(clock(),'forecast from',source,flush=True)
    preds=np.stack(allscores)
    np.save(A/'ahead.npy',preds.astype('f4'))
    obs=np.stack([target(f)[TRAIN:]for f in [0,1]])
    results={}
    def estimates(r,y):
        fam0=fam[142:]
        u,m=np.unique(fam0,return_inverse=True)
        w=np.random.default_rng(4577).multinomial(len(u),np.full(len(u),1/len(u)),4000)
        w=np.vstack([np.ones(len(m)),w[:,m]])
        num=w@mse(r).reshape(len(m),-1,6).sum(1)
        den=w@mse(y).reshape(len(m),-1,6).sum(1)
        return ci(1-num/den.clip(min=1.e-18))
    for src in [0,1]:
        for dst in [0,1]:
            out={};y=obs[dst]
            for j,key in enumerate(kernels):
                err=preds[src,dst,:,j]-y
                out[key]=dict(gain=estimates(err,y),focus=estimates(err[::2]-err[1::2],y[::2]-y[1::2]),
                  cells=(1-mse(err).reshape(-1,4,6).mean(0)/mse(y).reshape(-1,4,6).mean(0)).tolist())
            results[str(src)+str(dst)]=out
            print(src,dst,{k:np.round(np.array(out[k]['gain'])[:2,0],3).tolist()for k in ['mean','embedding','nameSum','queries','nameQueryX']},flush=True)
    save(A/'ahead.json',dict(targets=['F-E','KV','K','V','A','F'],models=list(kernels),results=results,code=sha(Path(__file__))))
if __name__=='__main__':
    with threadpool_limits(limits=4):forecast()

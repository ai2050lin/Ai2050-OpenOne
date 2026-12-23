"""Signed response models trained on the old genus panel. No triple at test time."""
from p4578_stats import *
from p4577_ahead import observe
L=142*4
def targets(f):
    s=center11(oriented(get(f)))
    return s[:,:,[1,2,4,7]]-s[:,:,:1]
def gain(pred,truth,mode):
    # [test item, method, (nested) target, hue]
    n=N-142
    p=pred.reshape(n,4,len(pred[0]),-1,11)
    y=truth.reshape(n,4,1,-1,11)
    e=p-y
    if mode=='focus':
        y=y[:,::2]-y[:,1::2];e=e[:,::2]-e[:,1::2]
    if mode=='within':
        y=y.copy()
        for k in np.unique(gen[142:]):
            j=gen[142:]==k
            e[j]-=mean(e[j]);y[j]-=mean(y[j])
    # Same family resample for every prediction and baseline
    ids=splits['new']
    def avg(val):
        a=mse(val).sum(1)
        return boot(np.pad(a,[(142,0),(0,0),(0,0)]),ids).reshape(4001,*a.shape[1:])
    return 1-avg(e)/avg(y).clip(min=1.e-20)
def fit():
    inputs=np.load(A/'input.npz')
    obs=[observe(f)[:,2:]for f in [0,1]]
    y=[targets(f)for f in [0,1]]
    for f in range(2):
        clean=(np.load(D/f'hs20_{f}.npy',mmap_mode='r')[:,0,[0,3,6]].astype('u4')<<16).view('f4')
        obs[f]=np.concatenate([obs[f],clean,np.stack([inputs['emb'],inputs['pred']],1)],1)
    results={};models={};predicted={}
    for src in (0,1):
        train=y[src][:L].reshape(L,-1)
        mu=train.mean(0)
        features=np.concatenate([obs[src][:L],obs[0][L:],obs[1][L:]],0)
        features-=features[:L].mean(0)
        features/=np.linalg.norm(features,axis=-1,keepdims=True).clip(min=1.e-8)
        c,n,q,n20,w20,q20,e,p=[a@a[:L].T for a in features.transpose(1,0,2).astype('f8')]
        cat=np.tile(np.arange(4),N)+length*4
        cat=np.r_[cat,cat[L:]]
        kernels=dict(mean=np.zeros_like(c),lengthForm=(cat[:,None]==cat[None,:L]).astype(float),embedding=e,pred8=p,
             name8=c,query8=(n+q)/2,add8=(c+n+q)/3,prod8=(c+n+q+c*n+c*q+n*q)/6,
             query20=(n20+w20+q20)/3)
        values=[]
        for k in kernels.values():
            coef=la.solve(k[:L]+np.eye(L),train-mu,assume_a='pos')
            values.append((k[L:]@coef+mu).reshape(2,-1,5,4,11))
        predicted['src'+str(src)]=np.stack(values,2).astype('f4')
        for dst in (0,1):
            pred=predicted['src'+str(src)][dst].astype('f8')
            suffix=str(src)+str(dst)
            result={}
            for mode in ['total','focus','within']:
                v=gain(pred,y[dst][L:],mode)
                first=list(kernels).index('prod8')
                tab={}
                for j,key in enumerate(kernels):
                    tab[key]=dict(gain=ci(v[:,j]),vs=ci(v[:,first]-v[:,j]))
                    # hs20 is downstream of B13. Never treat it as a forecast of B13.
                    if key=='query20':
                        for t in [1,3]:
                            for col in tab[key].values():col[t*4:t*4+4]=[None]*4
                result[mode]=tab
            results[suffix]=result
            models[suffix]={}
            for j,key in enumerate(names):
                a=y[src][:L,j].transpose(0,2,1).reshape(-1,4)
                coeff=la.lstsq(a[:,:3],a[:,3])[0]
                test=y[dst][L:,j];target=test[:,3]
                X=test[:,:3]
                # First set needs measured singles. Second set only uses hs8 forecasts.
                z=pred[:,first,j,:3]
                v=gain(np.stack([X.sum(1),coeff@X,z.sum(1),coeff@z,pred[:,first,j,3]],1),target,'total')[:,:,0]
                models[suffix][key]=dict(weights=coeff.tolist(),gain=ci(v),diff=ci(v[:,1]-v[:,0]))
            print(clock(),suffix,'prod8',v.shape,flush=True)
    np.savez(OUT78/'pred.npz',**predicted)
    save(OUT78/'ahead.json',dict(results=results,mix=models,groups=names,model=list(kernels),
      order='group x 1,2,4,7. vs=prod8 minus method. mix rows sum, learned, predicted sum, predicted learned, predicted triple. query20 excluded for B13.',code=sha(Path(__file__))))
if __name__=='__main__':
    with threadpool_limits(limits=4):fit()

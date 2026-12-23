"""Kernel transfer from the earlier panel. Clean queries vs controlled, explicitly paired input."""
from p4579_stats import *
from p4578_forecast import gain,L,observe
targets=['Q','K','V','KV','QKV','AmodKV','gate','up','reverseKV']
def response(f):
    y=center11(scores79(f))
    raw=y[:,0]-y[:,0,:1]
    return np.stack([raw[:,j]for j in [1,2,4,6,7]]+
       [y[:,1,6]-y[:,1,0]-raw[:,6],y[:,4,1]-y[:,0,0],y[:,4,2]-y[:,0,0],y[:,2,6]-y[:,2,0]],1)
def features79(f):
    def take(root,tag,stream):
        x=np.load(root/f'hs{tag}_{f}.npy',mmap_mode='r')
        return (x[:,stream,[0,3,6]].astype('u4')<<16).view('f4')
    v=take(Z,26,2)
    return np.concatenate([observe(f)[:,2:],take(D,20,0),v,v-take(Z,26,0)],1)
def models(src,obs):
    def gram(x):
        v=np.concatenate([x[src][:L],x[0][L:],x[1][L:]],0)
        v-=v[:L].mean(0)
        v/=np.maximum(1.e-8,np.linalg.norm(v,axis=-1,keepdims=True))
        return v.astype('f8')@v[:L].astype('f8').T
    c,n,q,n20,w20,q20,n26,w26,q26,dn,dw,dq=[gram([v[:,i]for v in obs])for i in range(12)]
    e=np.load(A/'input.npz')
    k20=(n20+w20+q20)/3
    k26=(n26+w26+q26)/3
    cat=length*4+np.arange(len(length))%4
    cat=np.r_[cat,cat[L:]]
    return dict(mean=np.zeros_like(c),lengthForm=(cat[:,None]==cat[None,:L]).astype(float),
      embedding=gram([e['emb']]*2),pred8=gram([e['pred']]*2),name8=c,prod8=(c+n+q+c*n+c*q+n*q)/6,
      query20=k20,query26=k26,add20=(c+k20)/2,add26=(c+k26)/2,
      prod20=(c+k20+c*k20)/3,prod26=(c+k26+c*k26)/3,paired26=(dn+dw+dq)/3)
def fit():
    obs=[features79(f)for f in (0,1)]
    y=[response(f)for f in (0,1)]
    results={};predicted={}
    for src in (0,1):
        train=y[src][:L].reshape(L,-1);mu=train.mean(0)
        values=[];kernels=models(src,obs);keys=list(kernels)
        for k in kernels.values():
            coeff=la.solve(k[:L]+np.eye(L),train-mu,assume_a='pos')
            values.append((k[L:]@coeff+mu).reshape(2,-1,len(targets),11))
        predicted['train'+str(src)]=np.stack(values,2).astype('f4')
        for dst in (0,1):
            pred=predicted['train'+str(src)][dst].astype('f8')
            result={}
            for mode in ['total','focus','within']:
                v=gain(pred,y[dst][L:],mode)
                tab={lab:ci(v[:,j]) for j,lab in enumerate(keys)}
                for a,b0 in [('prod26','prod20'),('prod26','lengthForm'),('prod26','add26'),('query26','query20'),('prod26','query26')]:
                    tab[a+'-'+b0]=ci(v[:,keys.index(a)]-v[:,keys.index(b0)])
                result[mode]=tab
            results[f'{src}{dst}']=result
            print(clock(),src,dst,np.round(np.array(result['total']['prod26'])[:,0],4))
        del kernels
    np.savez(O/'pred.npz',**predicted)
    save(O/'prediction.json',dict(targets=targets,models=keys,results=results,code=sha(Path(__file__))))
if __name__=='__main__':
    with threadpool_limits(limits=4):fit()

"""Exploratory offline prediction. Targets and labels kept out of all kernels."""
from p4722_score import *
def unit(x):return x/np.maximum(1e-10,np.linalg.norm(x,axis=-1,keepdims=True))
def kernel(x):
    x=unit(x.astype('float64'))
    return x@x.T
def fit(K):
    return np.linalg.solve((K[dev][:,dev]+.5*np.eye(count(dev))),K[dev][:,test]).T
def state(k,folder):
    with np.load(folder/f'h{k}.npz')as f:
        e=f['name'].reshape(len(pairs),2,-1)
        q=f['last']
    return diff(e),diff(q)
def form(tag):
    from collections import Counter
    rows=read(R/f'{tag}.json')['rows']
    names=[r for r in rows if r['form']=='latin'and r['h']==0 and r['k']==0]
    bag=[]
    for r in names:
        s=r['text'].splitlines()[2].lower()
        bag.append(Counter([s[i:i+3] for i in range(len(s)-2)]+r['ids'][r['lo']:r['end']]))
    keys=sorted(set().union(*bag),key=str)
    X=np.array([[b[k]for k in keys]for b in bag]).reshape(len(pairs),2,-1)
    L=np.array([r['end']-r['lo']for r in names]).reshape(len(pairs),2)
    return diff(X),diff(L)
def diagnose(tag):
    folder=R/tag
    X,L=form(tag)
    K={'length':kernel(L[:,None]),'form':kernel(X)}
    at={}
    for i in [0,4,8,14]:
        nm,q=state(i,folder)
        K['name'+str(i)]=kernel(nm)
        if i:
            a=[kernel(v) for v in q.transpose(1,0,2)]
            K['last'+str(i)]=sum(a)/4
            K['joint'+str(i)]=(K['last'+str(i)]+K['name'+str(i)])/2
            at[i]=a
    W={k:fit(v)for k,v in K.items()}
    stage=[]
    for i in range(4):
        for j in range(4):
            stage.append((i,j,{**W,'from14':fit(at[14][i]),'target14':fit(at[14][j])}))
    names=list(stage[0][-1].keys())
    output={'columns':names,'equal_length':count(L[test]==0)}
    score=np.load(folder/'test.npz')
    for k in [f for f in score.files if f.startswith('scores')]:
        v=score[k].astype(float)
        results=[];errors=[];scales=[]
        for i,j,methods in stage:
            lo,hi=ranges[j]
            u=1+i*7
            # natural pair contrast, effect of KO, effect of transfer
            y=np.stack([diff(z[:,:,j,lo:hi])for z in [v[0],v[0]-v[u],v[u+1]-v[u]]],axis=1)
            y=center(y)
            pred=np.stack([np.einsum('ij,jkl->ikl',m,y[dev])for m in methods.values()])
            scale=(y[test]**2).sum(-1)
            err=((pred-y[test])**2).sum(-1)
            errors.append(err);scales.append(scale)
            results.append(1-err.sum(1)/np.maximum(1e-16,scale.sum(0)))
        err=np.stack(errors).reshape(4,4,len(names),len(test),3)[off]
        scale=np.stack(scales).reshape(4,4,len(test),3)[off]
        np.savez(folder/f'prediction{k[6:]}.npz',error=err,zero=scale,matrices=results)
        def avg(mask):
            return (1-err[:,:,mask].sum(2)/scale[:,None,mask].sum(2)).mean(0)
        est=avg(np.ones(len(test),bool))
        output[k]=dict(mean=est.tolist(),equal=avg(L[test]==0).tolist(),by_source_target=np.stack(results).tolist())
        print(tag,k,list(zip(names,np.round(est[:,1]*100,2))))
    write(folder/'predict.json',output)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:diagnose(tag)

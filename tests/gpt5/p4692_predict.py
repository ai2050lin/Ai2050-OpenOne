"""Frozen before the first new endpoints. Use only pre-B14 features of the new cohorts."""
from p4692_panel import *
from p4691_predict import center,unit,levels
def features(x):
    # Estimate the question offset separately in each unlabeled cohort.
    x=x.astype(float)
    x-=x.mean(0)
    valid=np.linalg.norm(x,axis=(0,2))>1e-7
    return unit(unit(x[:,valid]).reshape(len(x),-1))

def gram(x,y):
    similarity=x@y.T
    return .75*similarity+.25*similarity**2

def estimate(train,test,response):
    mu=response.mean(0)
    return mu+test@np.linalg.solve(train+.4*np.eye(len(train)),response-mu)

def forecast(tag,train,out,n):
    assert not (out/'arms.npz').exists()
    z=np.load(train/'arms.npz')
    y=center(z['base'])
    effect=center(z['cycle_full'])-y
    labels=[r['group']for r in read(B/f'{tag}_known.json')]
    classes=np.array([[float(label==group)for group in vocabulary] for label in labels])
    source=np.array([r['cycle'] for r in read(B/f'{tag}_known.json')])
    new=np.array([r['cycle']for r in read(B/f'{tag}_new.json')])
    names=['mean','0','4','8','direct','joint']
    pred={key:np.zeros((n,11))for key in names+['delta','deltaDirect']}
    matrices=[]
    for k in levels:
        x=features(np.load(train/f'f{k}.npy'))
        query=np.load(out/f'f{k}.npy',mmap_mode='r')[:n]
        q=np.empty((n,x.shape[1]))
        for f in (0,1):q[f::2]=features(query[f::2])
        a,b=gram(x,x),gram(q,x)
        matrices.append((a,b))
        pred['direct' if k==14 else str(k)]=estimate(a,b,y)
    pred['mean'][:]=y.mean(0)
    # Soft category and within-category residual, using the old labels only.
    centers=classes.T@x/classes.sum(0)[:,None]
    weights=np.exp(8*q@unit(centers).T)
    weights/=weights.sum(1,keepdims=True)
    avg=classes.T@y/classes.sum(0)[:,None]
    residual_x=unit(x-classes@centers)
    residual_q=unit(q-weights@centers)
    early_train,early_test=matrices[2]
    ta=.75*gram(residual_x,residual_x)+.25*early_train
    tb=.75*gram(residual_q,residual_x)+.25*early_test
    pred['joint']=weights@avg+estimate(ta,tb,y-classes@avg)
    # Learn only the effect of the deterministic cyclic donor, without using its answer.
    da,db=gram(unit(x[source]-x),unit(x[source]-x)),gram(unit(q[new]-q),unit(x[source]-x))
    pred['deltaDirect']=estimate(da,db,effect)
    pred['delta']=estimate(.5*da+.25*a+.25*a*a[source][:,source],
                           .5*db+.25*b+.25*b*b[new][:,source],effect)
    pred['patched']=pred['joint']+pred['delta']
    pred['patchedDirect']=pred['direct']+pred['deltaDirect']
    left,right=np.triu_indices(11,1)
    assert all(np.isfinite(v).all()for v in pred.values())
    path=out/'forecast.npz'
    assert not path.exists()
    np.savez(path,**pred,**{key+'_55':v[:,left]-v[:,right]for key,v in pred.items()})
    write(out/'lock.json',dict(time=time.strftime('%F %T'),digest=sha(path),train=sha(train/'done.json'),
             features={k:sha(out/f'f{k}.npy')for k in levels},code=sha(Path(__file__))))

"""Test input has no category field. The two prompts use independently estimated endpoints."""
from p4691_panel import *
from p4690_predict import center,unit,encode,ridge,levels
def fit(ref,query,y):
    x,q=encode(ref,query)
    scores=q@x.T
    membership=np.arange(24)//3
    mu=y.mean(0)
    centers=x.reshape(8,3,-1).mean(1)
    weights=np.exp(8*q@unit(centers).T)
    weights/=weights.sum(1,keepdims=True)
    mean=y.reshape(8,3,11).mean(1)
    shared=weights@mean
    trainres=unit(x-centers[membership])
    testres=unit(q-weights@centers)
    direct=mu+ridge(x,q,y-mu)
    joint=shared+ridge(trainres,testres,y-mean[membership])
    return dict(mean=np.broadcast_to(mu,(96,11)),direct=direct,shared=shared,joint=joint,
                sim=scores,weight=weights)
def predict(tag,train,test):
    assert not (test/'arms.npz').exists()
    response=center(np.load(train/'arms.npz')['base']).reshape(3,24,2,11)
    archive={}
    for k in levels:
        ref=np.load(train/f'f{k}.npy').reshape(3,24,2,6,-1)
        query=np.load(test/f'f{k}.npy').reshape(96,2,6,-1)
        for r in range(3):
            for f in [0,1]:
                result=fit(ref[r,:,f],query[:,f],response[r,:,f])
                for label,value in result.items():archive[f'{k}_{r}_{f}_{label}']=value
    assert all(np.isfinite(a).all()for a in archive.values())
    path=test/'forecast.npz'
    assert not path.exists()
    np.savez(path,**archive)
    write(test/'lock.json',dict(time=time.strftime('%F %T'),digest=sha(path),code=sha(Path(__file__)),
        train=sha(train/'done.json'),features={k:sha(test/f'f{k}.npy')for k in levels}))

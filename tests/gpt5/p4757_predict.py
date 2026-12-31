from p4757_panel import *
from p4754_predict import forecast
def predict(h,receiver,y):
    early=list(h)
    def fit(X):
        # Only the first 16 topic families supply targets. No test partner as input.
        assert len(y)==TRAIN
        return forecast([a[:TRAIN]for a in X],y.astype(float),X).astype('float32')
    pa=fit(early);pr=fit(early+[receiver])
    # Derive orientation and size separately in the Euclidean metric after down_proj.
    return pa,pr
def cross(delta):
    return np.concatenate([np.roll(a,4,axis=0)for a in (delta[:TRAIN],delta[TRAIN:])])


def margins(lp):
    a,b=np.split(lp[:,:,1].astype(float),2,axis=1)
    x=a-b
    return np.stack([(x[:,::2]-x[:,1::2])/2,(x[:,::2]+x[:,1::2])/2],-1)
doses=[3,14,9,15,10]
def joint(h,lp):
    # Concurrent two-scene forecast, no labels/foil/candidate embeddings in test features.
    y=margins(lp)
    y=np.concatenate([y[:1],y[3:4]-y[:1],y[doses]-y[3:4]],0)
    tr=TRAIN//2
    X=[u[::2]+sgn*u[1::2] for u in h for sgn in (1,-1)]
    pred=forecast([u[:tr]for u in X],y.transpose(1,0,2).reshape(tr,-1),X).reshape(N//2,len(y),2).transpose(1,0,2)
    levels=pred[0]+pred[1]+pred[2:]
    pick=np.array(doses)[(levels[:,:,0]-abs(levels[:,:,1])).argmax(0)]
    return pred,pick,y.mean(1)

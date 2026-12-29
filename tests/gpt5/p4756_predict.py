from p4756_panel import *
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
    return np.concatenate([np.roll(a,8,axis=0)for a in (delta[:TRAIN],delta[TRAIN:])])

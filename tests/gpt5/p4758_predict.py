from p4758_panel import *
from p4754_predict import forecast
def fit(x,y):
    # Frame zero only. Whole families left out together for all discovery outputs.
    out=np.zeros((N,y.shape[1]),np.float32)
    for fold in [-1,0,1,2,3]:
        ids=np.arange(N)
        use=tr if fold==-1 else tr[(tr//8)%4!=fold]
        take=hold if fold==-1 else ids[(ids<128)&((ids//8)%4==fold)]
        out[take]=forecast([v[use]for v in x],y[use].astype(float),[v[take]for v in x])
    return out
def rotate(x):
    return np.concatenate([np.roll(y,8,axis=0) for y in (x[:128],x[128:384],x[384:])])
def policy(h,margin):
    # Only OOF intervention margins from training families enter the calibrator.
    y=np.zeros((N,5))
    y[tr]=(margin[choices]-margin[3]).T
    estimate=forecast([v[tr] for v in h],y[tr],h)
    return estimate,np.argmax(estimate,axis=1)

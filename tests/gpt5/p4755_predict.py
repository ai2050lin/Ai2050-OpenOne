"""One-way family cross-fit. No test clean, endpoint, or donor answer feature."""
from p4755_panel import *
from p4754_predict import forecast
def estimate(x14,damaged,clean,change,ideal):
    # x14 [noun, last, earlier topic, later topic]; physically sorted, not sorted by gold.
    y=np.concatenate([clean,change,ideal],1)
    pred=np.empty((6,N,clean.shape[-1]),np.float32)
    f=np.arange(N)//32;f[E:]=(np.arange(N-E)//16)
    for task in range(5):
        ii=np.arange(E+task,N,4)if task<4 else np.arange(E)
        for fold in [0,1]:
            tr=ii[f[ii]%2!=fold];te=ii[f[ii]%2==fold]
            early=x14[:,tr];test=x14[:,te]
            pred[0,te]=clean[tr].mean(0)
            pred[1,te]=forecast(early,clean[tr].astype(float),test)
            est=forecast([*early,damaged[tr]],y[tr].astype(float),[*test,damaged[te]])
            pred[2:5,te]=np.stack(np.split(est,3,axis=-1))
    pred[5,:E]=np.roll(pred[4,:E],64,axis=0)
    pred[5,E:]=np.roll(pred[4,E:],32,axis=0)
    assert np.isfinite(pred).all()
    return pred

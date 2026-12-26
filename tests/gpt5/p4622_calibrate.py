"""Exploration after q11. Calibrate a single response scale without the two evaluation families."""
from p4622_score2 import *
def evaluate(u,v,m):
    z=np.stack([np.flatnonzero(r%12<4)+12 for r in u['q']])
    natural=v['base'][u['ids'][:,4:],:11][:,None].astype(float)
    row=v['score'][:,:,m*36:m*36+36,:11]
    real=np.take_along_axis(row,z[:,None,:,None],axis=2).astype(float)
    h=real.argmax(-1)!=natural.argmax(-1)
    assert np.array_equal(h,np.load(U/'results.npz')[['base','protected'][m]+'_real'])
    def center(a):return a-a.mean(-1,keepdims=True)
    observed=center(real-natural);pred=center(u['du'][m,:,:,4:])
    ed=families[test,None,None];rec=families[u['ids'][:,None,4:]//12+50]
    beta=np.zeros((51,1,16));n=[]
    for e,r in set(zip(np.repeat(ed.ravel(),16),rec.ravel())):
        train=(ed!=e)&(ed!=r)&(rec!=e)&(rec!=r)
        mask=(ed==e)&(rec==r)
        n.append(int(train.sum()))
        ratio=(train[...,None]*pred*observed).sum()/(train[...,None]*pred**2).sum()
        beta[mask]=ratio
    def rms(t):return np.sqrt((t**2).mean())
    a=u['y'][:,None,4:].astype(float)
    res=dict(beta=np.quantile(beta,[0,.5,1]).tolist(),minPairs=min(n),error=[rms(observed),rms(observed-pred),rms(observed-beta[...,None]*pred)])
    for k,base in [('q5',a),('q11',natural)]:
        j=base.argmax(-1)[...,None]
        def shift(y):return y-np.take_along_axis(y,j,-1)
        for tag,val in [('uncal',pred),('cal',beta[...,None]*pred)]:
            raw=np.where(np.arange(11)==j,-np.inf,shift(base+val))
            p=raw.max(-1)
            res[k+tag]=metric(p,h)
    print(m,res)
    return res
def main():
    check_write(U,1<<20)
    u=np.load(valid('predict1')/'pred.npz')
    v=np.load(valid('test1')/'test.npz')
    write(U/'calibration.json',[evaluate(u,v,m)for m in range(2)])
if __name__=='__main__':main()

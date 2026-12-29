"""No endpoint or target activation in the predicted example. Stratified by task or observed layout."""
from p4754_panel import *
def forecast(x,y,test):
    K=0.;H=0.;used=0
    for a,b in zip(x,test):
        a=a.astype(np.float64);b=b.astype(np.float64)
        u=a.mean(0);a-=u;b-=u
        scale=(a*a).sum()/len(a)
        if scale<1.e-10:continue
        K+=a@a.T/scale;H+=b@a.T/scale;used+=1
    base=y.mean(0)
    if not used:return np.tile(base,(len(test[0]),1))
    return base+H@np.linalg.solve(K+np.eye(len(K))*used*.3,y-base)
def predict(tag,d,g,zfit):
    # zfit here is an array of labels for the role folds only. A held family never trains its own predictions.
    ids=np.array([ss+uu for ss,uu in zip(g['S'],g['U'])])
    out=np.zeros((5,N,16),np.float32)
    oldz=np.load(prev/tag/'natural.npy',mmap_mode='r')
    for j,h in enumerate([0,8,14]):
        a=np.load(prev/tag/f'h{h}.npy',mmap_mode='r')
        x=np.load(d/f'h{h}.npy',mmap_mode='r')
        for q in range(4):
            tr=np.arange(q,512,4);te=tr.copy()
            y=oldz[tr][:,ids[q]].astype(float)
            out[0,te]=y.mean(0)
            out[1+j,te]=forecast(a[:,tr],y,x[:3,te])
            if q==2:
                for fold in range(2):
                    test=np.arange(fold,128,2);train=np.arange(1-fold,128,2)
                    out[0,512+test]=y[train].mean(0)
                    out[1+j,512+test]=forecast(a[:,tr[train]],y[train],x[:3,512+test])
        # Exact same physical layout, same first cue label and gap, no semantic priority feature.
        for pos in range(4):
            for fold in range(2):
                def layout(f):
                    ix=C+np.arange(f,32,2)*16+4*(pos//2)
                    return np.concatenate([ix+8*item+u for item in (0,1) for u in (pos%2,3-pos%2)])
                te=layout(fold);tr=layout(1-fold)
                y=zfit[tr-C].astype(float)
                out[0,te]=y.mean(0)
                out[j+1,te]=forecast(x[:,tr],y,x[:,te])
    out[4,:512]=np.roll(out[3,:512],4,axis=0)
    out[4,512:C]=np.roll(out[3,512:C],2,axis=0)
    out[4,C:]=np.roll(out[3,C:],32,axis=0)
    assert np.isfinite(out).all()
    np.save(d/'pred.npy',out)
    write(d/'pred_lock.json',dict(sha=sha(d/'pred.npy'),when=time.strftime('%F %T'),arms=ARMS[7:12],source='P4753 prior primary attributes and alternate-family P4754 roles only'))
    return out

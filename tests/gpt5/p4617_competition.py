from p4617_mechanism import *
from p4617_metrics import *
def models(x,idx,prior=None):
    # only natural response and singleton changes observed for calibrated models
    known=np.zeros_like(x);known[bits]=x[bits]
    single=np.zeros_like(x);single[4]=x[4]
    yield 'null',np.zeros_like(x)
    yield 'b26',expand(single)
    yield 'add',expand(known)
    w=np.load(J/'coeff.npy')[families[idx]%4]
    for q,key in enumerate(['linear','quadratic']):
        d=known.copy()
        for r,(a,b)in enumerate(pairs):
            d[a+b]=center(np.einsum('nijk,nk->nij',features2(known,a,b),w[:,r,q]))
        yield key,expand(d)
    if prior is not None:
        for k,label in enumerate(['mean','length','lex','embedding','joint']):
            yield label,prior[k].transpose(2,0,1,3)
    exact2=known.copy()
    for a,b in pairs:exact2[a+b]=x[a+b]-known[a]-known[b]
    yield 'measured2',expand(exact2)
def minimal(event):
    out=event.copy()
    for m in range(1,16):
        out[m]&=~np.any(event[[i for i in range(m)if (i&m)==i]],axis=0)
    return out
def stats(y,idx,prior=None):
    natural=y[:1]
    x=center(y-natural);d=diff(x)
    assert abs(expand(d)-x).max()<1e-9
    z=natural.argmax(-1)
    ok=z[0]==g[idx,None]
    change=(y.argmax(-1)!=z)&ok
    high=[m for m in masks if m.bit_count()>=3]
    true=minimal(change)
    pos=true[masks].any(0)
    participants=true.any(0)
    matrix={};res={};errors={};allPred={}
    orders=[(d[[m for m in range(16) if m.bit_count()==i]]**2).mean((0,2,3)) for i in [1,2,3,4]]
    matrix.update(orderEnergy=summary(np.stack(orders,-1),idx),nPos=int(pos.sum()),allChanged=int(participants.sum()),nGood=int(ok.sum()))
    for label,p in models(x,idx,prior):
        allPred[label]=p
        loss=sq(p-x)
        e=loss[masks].mean((0,2))
        event=((natural+p).argmax(-1)!=z)&ok
        pred=minimal(event)
        tp=(event&change)[masks].sum()
        ng=change[masks].sum();nc=event[masks].sum()
        errors[label]=e
        def rate(a,b):return float(a/b)if b else None
        res[label]=dict(mse=summary(e,idx),high=summary(loss[high].mean((0,2)),idx),tp=int(tp),pred=int(nc),gold=int(ng),prec=rate(tp,nc),recall=rate(tp,ng),f1=rate(2*tp,nc+ng),
          exact=rate(np.sum((true==pred).all(0)&participants),participants.sum()),
          exactJoint=rate(np.sum((true==pred).all(0)&pos),pos.sum()),predMinimal=int(pred[masks].sum()),minhits=int((pred&true)[masks].sum()),nmin=int(true[masks].sum()))
    matrix['models']=res
    for a,b in [('add','quadratic'),('linear','quadratic'),('mean','joint'),('null','joint'),('lex','joint')]:
        if a in errors and b in errors:matrix[a+'Minus'+b]=ci(errors[a]-errors[b],idx)
    if prior is not None and np.array_equal(idx,np.arange(101)):
        np.savez(J/'routePred.npz',**allPred)
    return matrix
def evaluate():
    check_write(J,1<<27)
    d=data('route1');c=read(J/'coeff.json')
    assert c['coeff']==sha(J/'coeff.npy')and c['time']<read(d/'plan.json')['start']
    old=np.load(Z/'late1/scores.npy').astype(float)
    y=np.load(d/'scores.npy').astype(float)
    p=np.load(J/'predictions.npz')['routes']
    result={'old':stats(old,test)}
    for name,idx in strata17().items():result[name]=stats(y[:,idx],idx,p[:,idx])
    write(J/'route.json',result)
    for key in ['old','hold','pass']:
        a=result[key];print(key,a['nGood'],a['nPos'],a['allChanged'],a['addMinusquadratic'])
        for k,v in a['models'].items():
            if k in ['add','quadratic','linear','measured2','joint','mean','null']:print(k,*[round(v[f]or 0,6)for f in ['mse','high','f1','exactJoint']])
if __name__=='__main__':evaluate()

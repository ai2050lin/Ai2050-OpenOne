"""Group-held-out forecasts. No endpoint from a test object or from frame 8 is used to fit."""
from p4665_plan import *
import sys
from threadpoolctl import threadpool_limits
methods=['zero','mean','surface','embed','hs4','hs8','joint']
def get(tag):
    doc=read(B/(tag+'.json'))
    d=B/(tag[0]+'1')
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    return doc,d
def terms(y):
    q=np.stack([y[i|j]-y[i]-y[j]+y[0] for i,j in [(1,2),(1,4),(2,4)]],axis=1).astype(float)
    return q-q.mean(-1,keepdims=True)
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def states(doc,d):
    # One bank per frame x recipient. Deterministic feature maps without endpoint selection.
    idx=np.array([[a['rec'],a['donor']]for a in doc['arms']if a['mode']=='far'])
    rows=doc['rows']
    form=[]
    for r in rows:
        name=r['ids'][r['start']:r['end']]
        text=r['text'].split('\n')[1]
        features=[('n',len(name)),('c',len(text)),('g',tuple(np.diff(r['pos']))),('last',name[-1])]
        features += [('piece',q)for q in name]+[('ch',q)for q in text]+[('suf',j-r['end'],c)for j,c in enumerate(r['ids']) if j>=r['end']]
        form.append(features)
    vocab={k:i for i,k in enumerate(sorted(set(q for u in form for q in u)))}
    x=np.zeros((len(form),len(vocab)),np.float32)
    for i,seq in enumerate(form):x[i,[vocab[v]for v in seq]]=1
    def kernel(features):
        groups=[]
        for v in features:
            h=unit(v.astype(np.float32))
            groups.append(h@h.T)
        base=sum(groups)/len(groups)
        return ((base+base**2)/2).astype(float)
    mats=[kernel([x[idx[:,0]],x[idx[:,1]],x[idx[:,0]]-x[idx[:,1]]])]
    for k in [0,4,8]:
        v=np.load(d/f'early{k}.npy')
        a=v[idx[:,0]]
        b=v[idx[:,1]]
        # name mean and final piece, query attribute and final position, and conditional difference
        mats.append(kernel([a[:,i]for i in range(4)]+[b[:,i]for i in range(2)]+[a[:,i]-b[:,i] for i in range(4)]))
    mats.append(sum(mats[1:])/3)
    return mats,idx
def fit(tag):
    check_write(B,1<<28)
    doc,d=get(tag)
    mats,idx=states(doc,d)
    records=doc['rows']
    words=read(prev/'words.json')
    groups=np.array([words[r['obj']]['group'] for r in records])
    obj=np.array([r['obj']for r in records])
    frames=np.array([r['frame'] for r in records])[idx[:,0]]
    fam=groups[idx[:,0]]
    assert np.array_equal(frames,np.tile(np.arange(9),114))
    y=np.load(d/'scores.npz')['y'][:,[i for i,r in enumerate(doc['arms'])if r['mode']=='far']].astype(float)
    preds=np.full((2,len(methods),len(idx),33),np.nan)
    split=[]
    for strict in [0,1]:
        for family in sorted(set(fam)):
            test=np.flatnonzero(fam==family)
            exclude=obj[idx[test].flatten()] if strict else obj[idx[test,0]]
            train=np.flatnonzero((frames!=8)&(fam!=family)&~np.isin(obj[idx],exclude).any(1))
            assert not set(train)&set(test) and len(train)>180
            split.append(dict(family=family,strict=strict,train=train.tolist(),test=test.tolist()))
            labels=terms(y[:,train]).reshape(len(train),-1)
            mu=labels.mean(0)
            preds[strict,0,test]=0
            preds[strict,1,test]=mu
            for k,h in enumerate(mats,2):
                A=h[np.ix_(train,train)]
                beta=np.linalg.solve(A+.1*np.eye(len(train)),labels-mu)
                preds[strict,k,test]=h[np.ix_(test,train)]@beta+mu
            print(time.strftime('%T'),tag,strict,family,len(train),flush=True)
    assert np.isfinite(preds).all()
    dst=B/(tag+'_pred.npz')
    assert not dst.exists()
    np.savez(dst,pred=preds,frames=frames,fam=fam,idx=idx,methods=methods)
    write(B/(tag+'_folds.json'),split)
    write(B/(tag+'_lock.json'),{str(f.relative_to(ROOT)):sha(f)for f in [dst,Path(__file__),B/(tag+'_folds.json'),d/'scores.npz',B/'protocol.md']})
if __name__=='__main__':
    with threadpool_limits(limits=3):fit(sys.argv[1])

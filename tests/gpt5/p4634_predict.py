from p4634_extra import *
from sklearn.feature_extraction.text import TfidfVectorizer
def outputs(y):
    Y=y[:,:,10].astype(float)-y[:,:,9]
    yG,yR,yGR,sh,left=Y[1:]-Y[0]
    return np.stack([yG,yR,yGR,yGR-yG-yR,sh,left],axis=-1)
def main():
    check_write(F,1<<30)
    assert not (F/'lock.json').exists() and not (F/'test1').exists()
    fit=valid('fit1');p=valid('early1')
    rr=read(F/'design.json')['rows']
    tr=read(fit/'audit.json')['ix'];train=np.array([i for i in tr if rr[i]['kind']=='main'])
    assert all(rr[i]['tag']=='train'and not rr[i]['frame'] for i in train)
    assert set(rr[i]['group']for i in train).isdisjoint({o['group']for o in rr if o['tag']!='train'})
    Y=outputs(np.load(fit/'y.npy'))[[tr.index(i) for i in train]]
    mu=Y.mean(0)
    feat=np.load(p/'features.npz')
    def kernel(v):
        x=np.asarray(v,dtype=float).reshape(len(rr),-1)
        x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
        c=x@x[train].T
        return (c+c*c)/2
    words=[o['names'][1] for o in rr]
    lng=np.array([o['length'][1] for o in rr])
    K={'length':kernel(np.eye(12)[lng]),'char':kernel(TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform(words).toarray())}
    for k in ['x0','x8']:K[k]=kernel(feat[k])
    K['local']=kernel(feat['z'].transpose(1,0,2,3))
    K['mix']=np.mean(list(K.values()),0)
    pred=dict(zero=np.zeros((len(rr),6)),mean=np.tile(mu,(len(rr),1)))
    for k,w in K.items():
        pred[k]=mu+w@np.linalg.solve(w[train]+.1*np.eye(len(train)),Y-mu)
    np.savez(F/'pred.npz',**pred)
    files=[F/'pred.npz',F/'design.json',F/'extra.json',p/'done.json',fit/'done.json',Path(__file__),Path(__file__).with_name('p4634_actual.py')]
    write(F/'lock.json',dict(files={str(k.relative_to(ROOT)):sha(k)for k in files},time=time.strftime('%F %T'),train=train.tolist(),cols=['G','R','GR','interaction','shuffle','left'],mean=mu.tolist()))
    print('locked',len(train),mu)
if __name__=='__main__':main()

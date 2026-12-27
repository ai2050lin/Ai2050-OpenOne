"""Forecast at hs14. Test rows remain anonymous apart from their slot order."""
from p4690_panel import *
levels=[0,4,8,14]
def center(x):
    return x.astype(float)-x.mean(-1,keepdims=True,dtype=float)
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def encode(ref,query):
    # [reference or query, slot, channel]
    mu=ref.mean(0,dtype=float)
    varying=np.ptp(ref,axis=0).max(1)>1e-7
    ref=unit((ref-mu)[:,varying])
    query=unit((query-mu)[:,varying])
    def flatten(x):
        return x.reshape(len(x),-1)/np.sqrt(x.shape[1])
    return flatten(ref),flatten(query)
def ridge(x,q,y):
    def kernel(cos):
        return .75*cos+.25*cos**2
    return kernel(q@x.T)@np.linalg.solve(kernel(x@x.T)+.4*np.eye(len(x)),y)
def infer(ref,query,y,byclass):
    x,q=encode(ref,query)
    mu=y.mean(0)
    output={'mean':np.broadcast_to(mu,(len(q),11)), 'direct':mu+ridge(x,q,y-mu)}
    if byclass:
        centers=x.reshape(8,4,-1).mean(1)
        members=np.arange(32)//4
        scores=q@unit(centers).T
        weights=np.exp(8*scores)
        weights/=weights.sum(1,keepdims=True)
        residual=unit(x-centers[members])
        testres=unit(q-weights@centers)
        classmean=y.reshape(8,4,11).mean(1)
        common=weights@classmean
        output.update(sim=scores,shared=common,joint=common+ridge(residual,testres,y-classmean[members]))
    return output
def anchor(tag,dev):
    rows=read(prior89/(tag+('_dev' if dev else '_test')+'.json'))
    ids=[i for i,r in enumerate(rows) if r['category']=='plant' and r['frame']==0]
    new=read(B/(tag+('_dev' if dev else '_test')+'.json'))
    keys=lambda r:(r['obj'],r['version'],r['role'])
    assert [keys(rows[i])for i in ids]==[keys(r)for r in new if r['plant']]
    return np.array(ids)
def feature(folder,k):
    return np.load(folder/f'f{k}.npy',mmap_mode='r')
def predict(tag,train,test):
    assert not (test/'arms.npz').exists()
    train89=prior89/(tag[0]+'t')
    test89=prior89/tag[0]
    tr=anchor(tag,True)
    te=anchor(tag,False)
    known=center(np.load(train/'arms.npz')['base'])
    objects=known[:192].reshape(32,3,2,11)
    plants1=known[192:].reshape(103,4,11)
    plants0=center(np.load(train89/'arms.npz')['base'][tr]).reshape(103,4,11)
    output={}
    for k in levels:
        train_x=feature(train,k)
        test_x=feature(test,k)
        x=train_x[:192].reshape(32,3,2,6,-1)
        q=test_x[:576].reshape(96,3,2,6,-1)
        def changes(z,j):
            return np.concatenate([z[:,0,j],z[:,f,j],z[:,f,j]-z[:,0,j]],1)if f else z[:,0,j]
        for f in range(3):
            for role in range(2):
                y=objects[:,f,role]-(objects[:,0,role] if f else 0)
                result=infer(changes(x,role),changes(q,role),y,True)
                for name,value in result.items():output[f'{k}_{f}_{role}_{name}']=value
        # P4689 did not collect hs4 on the original plant prompts.
        if k==4:continue
        # Preserve paired order: Latin flower, Latin foliage, common flower, common foliage.
        features=[]
        for new,old_dir,idx,cut in [(train_x,train89,tr,192),(test_x,test89,te,576)]:
            old_x=feature(old_dir,k)[idx]
            joint=np.concatenate([old_x,new[cut:],new[cut:]-old_x],1)
            features.append((old_x,joint))
        for j in range(4):
            for f,y in enumerate([plants0,plants1-plants0]):
                result=infer(features[0][f][j::4],features[1][f][j::4],y[:,j],False)
                output[f'p{k}_{f}_{j}']=result['direct']
    assert all(np.isfinite(v).all()for v in output.values())
    path=test/'forecast.npz'
    assert not path.exists()
    np.savez(path,**output)
    write(test/'lock.json',dict(time=time.strftime('%F %T'),digest=sha(path),code=sha(Path(__file__)),
        train=sha(train/'done.json'),features={k:sha(test/f'f{k}.npy')for k in levels},prior=sha(prior89/'final.json')))

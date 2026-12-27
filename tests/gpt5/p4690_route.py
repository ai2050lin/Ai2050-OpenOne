"""Post-registration checks for lexical overlap and held wording transfer."""
from p4690_objects import *
def novel(tag):
    def tokens(stage):
        rows=read(B/f'{tag}_{stage}.json')
        return [set(r['ids'][r['lo']:r['hi']])for r in rows[::6] if not r['plant']]
    ref=tokens('dev')
    return np.array([not any(test&item for item in ref[4*g:4*g+4])
                    for g,test in zip(labels,tokens('test'))])
def score(ref,test):
    # Remove per-frame reference mean, learn prototypes ONLY on original wording.
    mu=ref.mean(0,dtype=float)
    proto=unit(unit(ref[:,0]-mu[0]).reshape(8,4,2,-1).mean(1))
    features=unit(test-mu)
    sims=np.einsum('nfri,cri->nfc',features,proto)/2
    good=(sims==sims.max(-1,keepdims=True))
    return good[np.arange(96),:,labels]/good.sum(-1)
def analyze(tag):
    nolex=novel('qwen')&novel('glm')
    pred,cat,y,ref,z=predictions(tag)
    dev=B/(tag[0]+'t')
    test=B/tag[0]
    result=dict(n=int(nolex.sum()),ids=np.flatnonzero(nolex).tolist(),
        cleanRate={k:v[nolex].mean()for k,v in cat.items()},last=[],name={},suffix={},effect={},accuracy={})
    dt,tt=[np.load(folder/'last.npy',mmap_mode='r')for folder in (dev,test)]
    for k in range(41):
        a=dt[k,:192].reshape(32,3,2,-1);b=tt[k,:576].reshape(96,3,2,-1)
        rates=score(a,b)
        result['last'].append([rates[:,0].mean(),rates[:,2].mean(),rates[nolex,2].mean()])
    for k in levels:
        for slot,key in [(slice(0,1),'name'),(slice(2,6),'suffix')]:
            a=feature(dev,k)[:192,slot].reshape(32,3,2,-1)
            b=feature(test,k)[:576,slot].reshape(96,3,2,-1)
            rates=score(a,b)
            result[key][k]=[rates[:,0].mean(),rates[:,2].mean(),rates[nolex,2].mean()]
    for k in [8,14]:
        axis=unit((ref-ref.mean(0))[labels])
        def projection(arm):
            scores=center(z[str(k)+arm]).reshape(y.shape)
            return ((y-scores)*axis).sum(-1).mean((1,2))
        true=projection('remove')
        random=np.stack([projection('perm'+str(j))for j in range(3)])
        result['effect'][k]=dict(clean=ci((true-random.mean(0))[nolex]),
            overlap=ci((true-random.mean(0))[~nolex]),allControls=[ci(true-x)for x in random])
    for name in methods:
        est=pred[14][name]
        result['accuracy'][name]={}
        for split,mask in [('old',labels<4),('new',labels>=4),('clean',nolex)]:
            result['accuracy'][name][split]=flips(y[mask,0],y[mask,2],est[mask,0],est[mask,0]+est[mask,2])
    print(tag,result['n'],result['cleanRate'],result['suffix'])
    write(B/f'{tag}_route.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:analyze(tag)

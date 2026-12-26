"""Assess Monte Carlo uncertainty at the borderline using 100k new class resamples."""
from p4658_stats import *
def check(tag):
    p=stage(tag,2)
    scores=dict(zip(read(p/'spec.json'),np.load(p/'y.npy').astype(float)))
    loss={k:square(center(v-scores['native']))for k,v in scores.items()}
    result={}
    for name in ['strict','new']:
        mask=subsets[name]
        groups_present=np.unique(groups[mask])
        weights=(groups[None,:]==groups_present[:,None])&mask[None,:]
        class_means=weights/weights.sum(1,keepdims=True)
        rng=np.random.default_rng(94658)
        n=len(groups_present)
        draws=rng.multinomial(n,np.full(n,1/n),size=100000)
        err=draws@(class_means@loss['erase'].T)
        alt=draws@(class_means@loss['quarter'].T)
        result[name]=np.quantile(1-alt/err,[.025,.975],axis=0).T.tolist()
    write(B/(tag+'_mc.json'),result)
    print(tag,result)
if __name__=='__main__':
    for tag in tags:check(tag)

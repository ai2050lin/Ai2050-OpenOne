"""Sensitivity to repeated token rows across the two parts of a scientific name."""
from p4651_audit import *
def clean(tag):
    p=L/(tag+'2')
    sel=np.array([j//2 not in {i//2 for i in read(p/'control.json')['shared_in_both']} for j in range(64)])
    w=np.load(L/(tag+'1')/'plantsteps.npz')
    y=np.load(p/'control.npz')
    a=np.load(L/(tag+'1')/'plantscores.npz')['scores'][0]
    val={}
    for k,v in zip(y['names'],y['scores']):
        x=f(v.astype('d'),w['targets'])-f(a.astype('d'),w['targets'])
        val[k]=(x[:,0]-x[:,4])[sel]
    z=(val['epithetEq']-val['genusEq']).reshape(-1,2).mean(1)
    out=dict(families=len(z),delta=z.mean(),ci=np.quantile(np.random.default_rng(4651).choice(z,size=(5000,len(z))).mean(1),[.025,.975]).tolist())
    print(tag,out)
    write(L/(tag+'2_clean.json'),out)
if __name__=='__main__':
    for q in 'qg':clean(q)

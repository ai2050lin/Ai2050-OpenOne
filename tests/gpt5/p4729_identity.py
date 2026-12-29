"""Post-hoc same-genus & same-colour retrieval. Compare signed scientific-name and alias contrasts."""
from p4729_score import *
check_write(R,1<<28)
masks=[]
for tag in MODELS:
    rows=read(R/f'{tag}.json')['rows']
    ids=[set(r['ids'][r['lo']:r['end']]) for r in rows[::2]]
    masks.append(np.load(R/tag/'correct.npy').all(-1)&np.array([x.isdisjoint(y) for x,y in zip(ids[::2],ids[1::2])]).reshape(N,4))
mask=np.array(masks).all(0).reshape(N,2,2).all(2)
g,j=np.where(mask);n=len(g)
idx=np.unique(g,return_inverse=True)[1]
assert n==36
rng=np.random.default_rng(4729)
bs=rng.multinomial(len(set(g)),np.ones(len(set(g)))/len(set(g)),20000)[:,idx]
bs=np.vstack([np.ones(n),bs])
sw=rng.choice([-1,1],size=(50000,len(set(g))))[:,idx]
report=dict(pairs=np.argwhere(mask).tolist(),groups=len(set(g)))
for tag in MODELS:
    d=R/tag;keys=read(d/'arms.json');z=np.load(d/'trace.npy')[-1].astype(float)
    def odd(k):return center((z[keys.index(k+'+')]-z[keys.index(k+'-')])[:,words])
    def calc(prefix,sign):
        y=np.stack([odd(k)for k in prefix],1).reshape(N,2,2,2,2,-1)[g,j]
        gap=(y[:,0]-sign*y[:,1]).reshape(n,2,-1)
        dot=(gap[:,0]*gap[:,1]).sum(1)
        cos=dot/(np.linalg.norm(gap[:,0],axis=1)*np.linalg.norm(gap[:,1],axis=1))
        return dict(mean_pair_cos=ci(bs@cos/bs.sum(1)),p=float((1+(sw@cos>=cos.sum()).sum())/50001),positive=int((cos>0).sum()))
    report[tag]={k:calc(['00'+str(i)+k for i in range(4)],-1)for k in ['full','proj','rest']}
    for k in (0,4):report[tag][f'fixed{k}']=calc(['fixed'+str(i)for i in range(k,k+4)],1)
    print(tag,[(k,x['positive'],np.round(x['mean_pair_cos'],3).tolist(),round(x['p'],3))for k,x in report[tag].items()])
print(report['groups'])
write(R/'identity.json',report)

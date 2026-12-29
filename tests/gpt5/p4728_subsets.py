"""Post hoc generalization subsets. Same measured objects and stored predictions."""
from p4728_score import *
seen={u['n'].split()[0]for p in read(prev27/'pairs.json')for u in p['pair']}
new=np.array([all(o['n'].split()[0]not in seen for o in g)for g in groups])
eligible=np.stack([np.load(R/t/'correct.npy')for t in MODELS]).all((0,1,4)).reshape(128,2,2).all(-1)
for tag in MODELS:
    d=R/tag;weights=W(int(new.sum()))
    H=np.load(d/'target0.npz')['H']
    mean=targets(tag)['H'].mean(0)
    x=dict(late=np.load(d/'privileged0.npy')[:,None,None])
    for m in ['h0','h8','h14']:x[m]=np.load(d/'forecast.npz')[m+'_H'][:512]
    base=weights@mse(group(H-mean))[new]
    z={k:ci(1-(weights@mse(group(H-v))[new])/base)for k,v in x.items()}
    f=np.load(d/'alias0.npz')
    dif=f['same_fixed']-f['same_random']
    mask=eligible.any(-1);w=W(int(mask.sum()))
    s=ci((w@(dif*eligible).sum(-1)[mask])/(w@eligible.sum(-1)[mask]))
    detail={}
    for i in [0,1]:
        mat=np.load(d/f"alias{i}.npz")
        for key,m in [('qualified',eligible),('noOverlap',eligible&mat['clean'].reshape(128,2,2).all(-1))]:
            detail[str(i)+key]=dict(n=m.sum(),**{k:mat['same_'+k][m].mean()for k in ['fixed','random','fixedColor','randomColor']})
    print(tag,z['h14'],z['late'],s)
    write(d/'subsets.json',summarize(dict(detail=detail,freshGroups=new.sum(),eligiblePairs=eligible.sum(),eligibleGroups=mask.sum(),fixedMinusRandom=s,unseenGenusGains=z)))

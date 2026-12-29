"""Exploratory only. Preserve unordered gold pairs and sign on shuffling names."""
from p4727_score import *
def controls(tag):
    d=R/tag;pp=read(R/'pairs.json')
    base=native(np.load(d/'base.npy')[:2000].astype(float))
    ko=native(np.load(d/'ablation.npy').astype(float))
    joint=np.load(d/'joint.npy').astype(float)
    out={}
    for group,sl in [('old',slice(122)),('fresh',slice(122,None))]:
        gold=np.array([[vocab.index(u['gold'][0][0])for u in p['pair']]for p in pp[sl]])
        oriented=np.sign(gold[:,1]-gold[:,0])[:,None,None]
        labels=np.sort(gold,1);label=labels[:,0]*11+labels[:,1]
        blocks=[np.where(label==g)[0]for g in np.unique(label)if (label==g).sum()>=2]
        idx=np.concatenate(blocks)
        same=label[idx,None]==label[None,idx]
        alt=same&~np.eye(len(idx),dtype=bool)
        pattern=np.eye(11)[labels[:,0]]-np.eye(11)[labels[:,1]]
        def a(x):return oriented*center((x[sl,:,0,0,:11]-x[sl,:,1,0,:11])*.5)
        z=a(base);y=a(ko[5])
        def compare(v):
            v=v[idx]
            v=v/(np.sqrt(sq(v))[...,None]+1e-25)
            c=v[:,0]@v[:,1].T
            truth=np.diag(c);null=(c*alt).sum(-1)/alt.sum(-1)
            gap=truth-null
            return [truth.mean(),null.mean(),gap.mean(),float((gap>0).mean())]
        stat=dict(n=len(idx),strata=len(blocks),natural=compare(z),clamp=compare(y),contribution=compare(z-y))
        def project(v):
            return v-((v*pattern[:,None]).sum(-1)*.5)[...,None]*pattern[:,None]
        stat['withoutGold']=compare(project(z-y))
        rng=np.random.default_rng(4727)
        v=project(z-y);v=v/(np.sqrt(sq(v))[...,None]+1e-25)
        sim=v[:,0]@v[:,1].T
        draws=sum(sim[b,rng.permuted(np.broadcast_to(b,(10000,len(b))),axis=1)].sum(1)for b in blocks)/len(idx)
        stat['permP']=(1+(draws>=np.diag(sim)[idx].mean()-1e-12).sum())/10001
        z=np.stack([odd(x)[sl,0,...,:2,:]for x in joint])
        e=sq(center(z)).sum((1,2))
        between=(z[...,:11].mean(-1)-z[...,11:].mean(-1))**2*(44/15)
        u=between.sum((1,2))
        def part(u):
            f=(u[...,1]-u[...,0])/e.sum(-1)
            return f[:,1]-f[:,0]
        xx=part(u)
        stat.update(group=xx,groupShap=shap(xx),restShap=shap(part(e-u)))
        out[group]=stat
    write(d/'control.json',summarize(out));print(tag,summarize(out['fresh']))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:controls(tag)

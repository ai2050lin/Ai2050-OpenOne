"""Analyze common qualification, repeated lookup effects, calibration-vs-confirmation, and near ties."""
from p4747_score import *
def compare(tag):
    d=R/tag;items=read(R/'panel.json');n=len(items)
    a=np.load(d/'qualified.npz');m=np.load(d/'match.npz')['pairs']
    valid=a['eligible'];q=a['strict'];w,r,h=m.T
    scores=np.load(d/'identity.npz')['logits'][:,:,11:].astype(float)
    x=a['winner']==a['goal'];loss=mse(scores);lab=a['goal']-11
    id0=np.arange(n*2);mask=np.eye(4)[lab]
    margin=scores[:,id0,lab]-np.max(np.where(mask[None],-np.inf,scores),axis=2)
    ids=np.where(q)[0]
    if len(ids):most=Counter(r[ids].tolist()).most_common(1)[0][0]
    else:most=-1
    each={}
    def sub(z):
        if not z.any():return {}
        k=z.repeat(2);l=k&x[0]&~x[1]
        return dict(nSpecies=int(z.sum()),lost=int(l.sum()),trueOnly=int((l&x[3]&~x[4]).sum()),wrongOnly=int((l&~x[3]&x[4]).sum()),
             rescues=x[:,l].sum(1).tolist(),uniqueStress=len(set(r[z])),uniqueWrong=len(set(w[z])),
             errors=loss[:,k].mean(1).tolist(),marginMAE=np.abs(margin[:,k]-margin[0,k]).mean(1).tolist(),
             stress=Counter(str(p)for p in r[z]),goal=Counter(vocab[items[p]['season']]for p in np.where(z)[0]))
    each['strict']=sub(q)
    each['noMajor']=sub(q&(r!=most))
    each['noOverlap']=sub(a['noOverlap'])
    each['sameFamily']=sub(a['withinFamily'])
    old_ids={int(v['id'][2:]) for g in read(prev/'groups.json')[384:] for v in g}
    new=np.array([item['id'] not in old_ids for item in items])
    each['newTarget']=sub(q&new)
    each['newTriple']=sub(q&new&new[w]&new[r])
    each['newBoth']=int((a['both']&new).sum())
    # no assumptions about independent errors for repeated donors
    each['byStress']={str(i):sub(q&(r==i))for i in sorted(set(r[q]))}
    each['bySeason']={vocab[t]:sub(q&np.array([item['season']==t for item in items]))for t in range(11,15)}
    t=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    tops=np.load(d/'natural.npz')['tokens'][0,:,0].reshape(2,2,n*2)
    each['format']=[Counter([t.decode([int(z)],skip_special_tokens=False)for z in top]).most_common(8)for top in tops[:,1]]
    each['exclusiveRows']=np.where(q.repeat(2)&~x[1]&(x[3]!=x[4]))[0].tolist()
    each['major']=items[most]if most!=-1 else None
    return each
def all_models():
    stats={k:compare(k)for k in MODELS}
    data={k:np.load(R/k/'qualified.npz')for k in MODELS}
    for field in ['both','eligible','same','strict','strictFull','noOverlap']:
        idx=np.logical_and.reduce([a[field]for a in data.values()])
        rows={}
        for k,t in data.items():
            x=t['winner']==t['goal'];hit=x[0]&~x[1]&idx.repeat(2)
            rows[k]=dict(lost=int(hit.sum()),rescues=x[:,hit].sum(1).tolist(),exclusive=[int((hit&x[i]&~x[j]).sum())for i,j in [(3,4),(4,3)]])
        stats[field]=dict(species=np.where(idx)[0].tolist(),readouts=rows)
        print(field,int(idx.sum()))
    pair=[np.load(R/k/'match.npz')['pairs'][:,:2] for k in data]
    q=np.logical_and.reduce([a['strict']for a in data.values()])
    stats['sameTriples']=np.where(q&np.all(pair[0]==pair[1],1)&np.all(pair[0]==pair[2],1))[0].tolist()
    write(R/'joint.json',stats)
if __name__=='__main__':all_models()

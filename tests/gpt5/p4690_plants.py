"""Disjoint within-genus, same-colour, paired identity contrasts."""
from p4690_stats import *
def prepare():
    rows=[read(B/f'{tag}_test.json')[576:]for tag in models]
    records=rows[0][::4]
    bins=collections.defaultdict(list)
    for i,r in enumerate(records):
        bins[r['names'][0].split()[0],tuple(r['gold'])].append(i)
    pairs=[]
    def name(r):
        return set(r['ids'][r['lo']:r['hi']])
    for (genus,palette),indices in bins.items():
        order=sorted(indices,key=lambda j:records[j]['obj'])
        for i,j in zip(order[::2],order[1::2]):
            clean=all(not name(table[4*a])&name(table[4*b+2]) for table in rows for a in [i,j]for b in [i,j])
            pairs.append(dict(a=i,b=j,names=[records[m]['names']for m in [i,j]],genus=genus,gold=palette,clean=clean))
    return pairs
def summary(values,groups):
    if not len(groups):return None
    keys,ids=np.unique(groups,return_inverse=True)
    mass=np.bincount(ids,weights=values)
    rng=np.random.default_rng(4690)
    flips=rng.choice([-1,1],size=(20000,len(keys)))
    prob=(1+np.sum(flips@mass>=mass.sum()-1e-10))/20001
    return dict(avg=ci(values,groups),p=prob)
def plant(tag,pairs):
    pred,z=stage(tag)
    current=center(z['base'][576:]).reshape(185,4,11)
    previous=center(np.load(prior89/tag[0]/'arms.npz')['base'][anchor(tag,False)]).reshape(185,4,11)
    def forecast(k,f):
        return np.stack([pred[f'p{k}_{f}_{j}']for j in range(4)],1)
    y0=forecast(14,0);dy=forecast(14,1)
    catalog=read(B/f'{tag}_test.json')[576::4]
    families=[r['family']for r in catalog]
    def token_match(i,j):
        return all(current[m].argmax(-1).tolist()==catalog[m]['gold']*2 for m in [i,j])
    ix=np.array([r['a']for r in pairs]);jx=np.array([r['b']for r in pairs])
    keep=np.array([np.delete(np.arange(11),r['gold'])for r in pairs])
    def contrast(values):
        diff=values[ix]-values[jx]
        return center(np.take_along_axis(diff[:,::2]-diff[:,1::2],keep[:,None,:],axis=-1))
    def cosine(v):
        return (unit(v[:,0])*unit(v[:,1])).sum(-1)
    true=contrast(current)
    evidence={'output':cosine(true),'prior':cosine(contrast(previous)),
              'novel':cosine(contrast(current-previous)),'crossQuestion':(unit(contrast(previous))*unit(true[:,::-1])).sum(-1).mean(1)}
    for k in [0,8,14]:
        estimate=contrast(forecast(k,0)+forecast(k,1))
        evidence['oppositeGain'+str(k)]=mse(true)-mse(true-estimate[:,::-1])
        evidence['ownGain'+str(k)]=mse(true)-mse(true-estimate)
        src=feature(B/tag[0],k)[576:].reshape(185,4,6,-1)
        delta=(src[ix]-src[jx]).reshape(len(ix),2,2,6,-1)
        evidence['name'+str(k)]=cosine(delta[:,:,0,0])
        evidence['suffix'+str(k)]=cosine(delta[:,:,:,2:].reshape(len(ix),2,-1))
    timeline=np.load(B/tag[0]/'last.npy',mmap_mode='r')
    for k in range(41):
        last=timeline[k,576:].reshape(185,4,-1)
        evidence['last'+str(k)]=cosine((last[ix]-last[jx]).reshape(len(ix),2,-1))
    for j,r in enumerate(pairs):
        r[tag]=dict(ok=token_match(r['a'],r['b']),**{key:float(v[j])for key,v in evidence.items()})
    return dict(initialMSE=ci(mse(y0-previous),families),deltaMSE=ci(mse(dy-current+previous),families),
                zeroMSE=ci(mse(current-previous),families),flips=flips(previous,current,y0,y0+dy),
                realStart=flips(previous,current,previous,previous+dy))
def main():
    pairs=prepare()
    output={tag:plant(tag,pairs)for tag in models}
    for key,subset in [('all',pairs),('clean',[p for p in pairs if p['clean']]),
                       ('qualified',[p for p in pairs if all(p[t]['ok']for t in models)])]:
        genera=[p['genus']for p in subset]
        report=dict(n=len(subset),groups=len(set(genera)))
        for tag in models:
            report[tag]={name:summary([p[tag][name]for p in subset],genera)for name in pairs[0][tag] if name!='ok'}
        output[key]=report
        print(key,len(subset),len(set(genera)))
        if subset:
            for t in models:print(t,[(k,round(float(report[t][k]['avg'][0]),4),round(float(report[t][k]['p']),4))for k in ['name0','name14','last14','last40','output','oppositeGain14','ownGain14']])
    write(B/'pairs.json',pairs)
    write(B/'plants.json',output)
if __name__=='__main__':main()

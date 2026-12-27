"""Exploratory controls on disjoint same-genus pairs. No label from the held genus is fitted."""
from p4690_plants import *
def lexical(tag):
    pairs=read(B/'pairs.json')
    rows=read(B/f'{tag}_test.json')[576:]
    def encode(row):
        word=row['names'][row['version']].lower()
        ids=row['ids'][row['lo']:row['hi']]
        return [len(ids),len(word),len(word.split()),*np.bincount([ord(x)-97 for x in word if 'a'<=x<='z'],minlength=26)]
    matrix=np.asarray([encode(row)for row in rows[::2]]).reshape(185,2,-1)
    delta=np.array([matrix[r['a']]-matrix[r['b']]for r in pairs])
    # Rescale by direction-specific RMS. Strong alignment on word shape limits semantic interpretation.
    def normalized(v):
        return v/np.maximum(np.sqrt((v**2).mean(0)),1e-8)
    scale=normalized(delta)
    overlap=(unit(scale[:,0])*unit(scale[:,1])).sum(-1)
    groups=np.array([r['genus']for r in pairs])
    data={}
    for key,keep in [('all',np.ones(len(pairs),bool)),('clean',np.array([r['clean']for r in pairs]))]:
        baseline=overlap[keep];g=groups[keep]
        rep=dict(shape=summary(baseline,g))
        for level in ['name0','name14','last14','output']:
            v=np.array([r[tag][level]for r in pairs])[keep]
            rep[level]=summary(v-baseline,g)
        # Remove the component linearly predictable from pair spelling and length differences.
        scores=[]
        for i,r in enumerate(pairs):
            a,b=[576+j*4 for j in (r['a'],r['b'])]
            scores.append((a,b))
        with np.load(B/tag[0]/'arms.npz')as z:
            y=z['base'].astype(float)
            diff=np.stack([y[a:a+4]-y[b:b+4]for a,b in scores])
        diff=center(diff[:,::2]-diff[:,1::2])
        residual=diff.copy()
        for genus in set(groups):
            train=groups!=genus
            for j in [0,1]:
                design=delta[:,j].astype(float)
                design/=np.maximum(np.sqrt((design[train]**2).mean(0)),1e-8)
                design=unit(design)
                a=design[train]
                coeff=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@diff[train,j])
                residual[~train,j]-=design[~train]@coeff
        aligned=[]
        for j,p in enumerate(pairs):
            stripped=center(np.delete(residual[j],p['gold'],axis=1))
            u,v=unit(stripped)
            aligned.append(float(u@v))
        rep['outputAdjusted']=summary(np.array(aligned)[keep],g)
        data[key]=rep
        print(tag,key, {k:np.round(v['avg'],3).tolist() for k,v in rep.items()})
    write(B/f'{tag}_spelling.json',data)
if __name__=='__main__':
    for tag in models:lexical(tag)

"""Post hoc cross-name test with a pre-outcome matched, disjoint candidate set."""
from p4580_predict import *
def main(f):
    # Compare scientific against common and conversely, subtract genus center
    # on each side separately. Reverse focus and change template at retrieval.
    z=feat(f)
    e=np.load(A/'input.npz')['emb']
    z['embedding']=e
    def reps(ff):
        d=feat(ff) if ff!=f else z
        d['embedding']=e
        v=take('V',ff)
        alpha=take('alpha',ff)[:,0,33]*mask[:,None,:]
        out=np.zeros((2320,11,128),'f4')
        out[mask]=v[:,0,6]
        d['H33']=np.einsum('rit,rtd->rid',alpha,out).mean(1)
        d['group6']=out.sum(1)/length[:,None]
        return {k:d[k].reshape(580,2,2,-1)for k in ['embedding','name8','terminal','whole','weighted','group6','H33']}
    a=reps(f);b0=reps(1-f)
    def sim(r,s):
        def u(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)
        return u(r-mean(r))@u(s-mean(s)).T
    keys=list(a)
    results={}
    for color in (False,True):
        m=np.zeros((580,len(a)+1))
        groups=set()
        for g in np.unique(gen[142:]):
            loc=np.flatnonzero(gen==g)
            if len(loc)<3:continue
            for form in [0,1]:
                sims=mean(np.stack([np.stack([sim(a[k][loc,form,j],b0[k][loc,1-form,1-j])for k in keys])for j in (0,1)]))
                for i,r in enumerate(loc):
                    toks=set(plants[r]['token'][form])
                    def disjoint(r2):return toks.isdisjoint(plants[r2]['token'][1-form])
                    if not disjoint(r):continue
                    elig=[j for j,s in enumerate(loc) if i!=j and disjoint(s) and (not color or gold[s]==gold[r])]
                    if not elig:continue
                    j=min(elig,key=lambda x:(abs(length[loc[x]*4+2*(1-form)]-length[r*4+2*(1-form)]),x))
                    scores=sims[:,i,i]-sims[:,i,j]
                    m[r,:-1]+=(scores>0)+.5*(scores==0)
                    m[r,-1]+=1
                    groups.add(g)
        q=boot(m,splits['new'])
        r=q[:,:-1]/q[:,-1:]
        table=dict(zip(keys,ci(r)))
        for k in ('name8','embedding','terminal','weighted'):
            table['whole-'+k]=ci(r[:,3:4]-r[:,keys.index(k):keys.index(k)+1])[0]
        results[str(color)]=dict(rows=int(m[:,-1].sum()),plants=int((m[:,-1]>0).sum()),genera=len(groups),table=table)
        np.save(B/f'alias{f}_{int(color)}.npy',m)
        print(color,results[str(color)])
    save80(f'alias{f}.json',results)
if __name__=='__main__':main(int(sys.argv[-1]))

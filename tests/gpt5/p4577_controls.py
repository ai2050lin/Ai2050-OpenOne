"""Additional descriptive checks on cohort composition; no tuning of the primary tests."""
from p4577_base import *
def run():
    ensure()
    v=np.load(A/'input.npz')['interaction'].reshape(N,4,2,3)
    sizes=np.array([(gen==g).sum()for g in gen])
    lengths=length.reshape(N,4)
    byFrame={}
    for j in range(2):
        err=v[:,:,j,0];within=v[:,:,j,1]
        # All pairs within genus, half mean squared distance. Equal weight per eligible species.
        corrected=within*sizes[:,None]/(sizes[:,None]-1).clip(min=1)
        table={}
        for label,s in splits.items():
            z=s[sizes[s]>=2]
            table[label]=dict(plants=len(z),raw=float(err[s].mean()),within=float(within[s].mean()),
                centroid=float((err[s]-within[s]).mean()),pairDisp=float(corrected[z].mean()),
                lengths=lengths[s][:,::2].mean(0).tolist())
        # Common length, form and focus distribution with overlap weights.
        vals=[]
        for k in range(4):
            for l in np.unique(lengths[:,k]):
                ids=[q[lengths[q,k]==l]for q in [splits['old'],splits['new']]]
                weight=min(map(len,ids))
                if weight:vals.append([weight,*[err[i,k].mean()for i in ids]])
        a=np.array(vals)
        table['sameLength']=dict(rows=int(a[:,0].sum()),means=np.average(a[:,1:],axis=0,weights=a[:,0]).tolist())
        byFrame[j]=table
        print(j,table,flush=True)
    save(A/'composition.json',byFrame)
if __name__=='__main__':run()

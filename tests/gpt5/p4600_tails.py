"""Post-hoc outlier accounting. Does not affect panel selection."""
from p4600_score import *
def tails(tag):
    dr=valid(tag)
    rows=jsonread(D/'panel.json')['panel'];f=np.array([u['target']['family'] for u in rows])
    tr=np.load(dr/'trace.npz')
    Y=readscores(dr,rows);Z=Y-Y.mean(-1,keepdims=True)
    losses=dict(zip(labels60,((Z-Z[:1])**2).mean((2,3,4))))
    fam=np.unique(f)
    def describe(a,b):
        def group(x):return np.array([x[f==v].mean() for v in fam])
        A=group(a);B=group(b);loo=1-(A.sum()-A)/(B.sum()-B)
        return dict(favorable=int((A<B).sum()),median=float(np.median(1-A/B)),low=float(loo.min()),high=float(loo.max()),
            largest=fam[A.argmax()],fraction=float(A.max()/A.sum()),worst=rows[int(a.argmax())]['target']['name'])
    summary={}
    for s,k in branches:
        name=f's{s}m{k}'
        states=[]
        for l in range(s,14):
            e=tr[f'{s}_{k}_{l}'].astype(float).reshape(len(rows),2,3,2,6)[...,0,:].mean((1,2))
            states.append(describe(e[:,0],e[:,4]))
        summary[name]=dict(states=states,behavior=describe(losses[name],losses[f'base{s}']))
    save(D/'tails.json',summary)
if __name__=='__main__':tails(sys.argv[1])

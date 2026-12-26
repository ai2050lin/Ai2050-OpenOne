"""Post-hoc test of uniform gain rescaling. Ratio of pooled means, not means of ratios."""
from p4615_score import *
def run():
    check_write(T,1<<24)
    raw=np.load(T/'CD.npz')
    masks=[np.ones(20,bool),np.array(read(T/'causal.json')['ok'][12:])]
    C,D=[raw[k].mean((1,4))for k in ('c','d')]
    out={}
    for tag,ix in zip(['all','pass'],masks):
        rng=np.random.default_rng(4615)
        ids=np.where(ix)[0];bt=rng.choice(ids,(8000,len(ids)))
        def compare(i,j):
            def one(k):
                def ratio(p):
                    c=C[p,k].mean(-2)
                    assert c.min()>.01
                    return D[p,k].mean(-2)/c
                return ratio(j)-ratio(i)
            return np.array([one(ids),*np.quantile(one(bt),[.025,.975],axis=0)]).T.tolist()
        out[tag]={'base_ratio':(D[0,ix].mean(0)/C[0,ix].mean(0)).tolist(),'M_vs_base':compare(1,0),'M_vs_active':compare(1,2),'equal_vs_active':compare(3,4)}
    write(T/'scale.json',out)
    print(out['all'])
if __name__=='__main__':run()

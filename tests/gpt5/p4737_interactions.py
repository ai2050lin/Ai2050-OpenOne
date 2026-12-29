"""Exploratory interaction contrast at fixed downstream intervention. No selection."""
from p4737_score import *
def diagnose(tag):
    d=R/tag;names=read(d/'arms.json')
    L=np.load(d/'scores.npz')['logits'].astype(float)
    z={k:center(L[i]-L[1])for i,k in enumerate(names)}
    row={}
    for key,B,D in [('real','R','PR'),('equal','S','PS')]:
        base=z[D]-z['P']-z[B]
        boot=np.random.default_rng(4737).integers(288,size=(10000,288))
        def total(x):return sq(x[:576]).reshape(288,2).sum(1)
        m=total(base)
        row[key]={}
        for mask in ['T','G','TG','C']:
            def c(name):return z[name+'_'+mask]
            v=c(D)-c('P')-c(B)
            g=total(v);b=1-g[boot].sum(1)/m[boot].sum(1)
            r=dict(drop=1-ratio(g,m),limits=np.quantile(b,[.025,.975]).tolist(),max_weight=float(m.max()/m.sum()),
                byFrame=[pct(sq(v[f:576:2]),sq(base[f:576:2]))for f in [0,1]])
            row[key][mask]=r
    write(R/f'{tag}_interaction.json',row)
    print(tag,row['real']['T'],row['equal']['T'])
if __name__=='__main__':
    for k in MODELS:diagnose(k)

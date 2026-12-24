"""Sensitivity checks for paired score losses, descriptive only."""
from p4599_score import *
def describe(tag):
    dr,z,rr,fam,gold=read(tag)
    base=np.load(D/'errors.npz')
    orders=jsonread(D/'result.json')
    main=np.arange(len(fam))<345;mask=main
    g=Family(fam[mask])
    profiles={}
    for L in (20,26,32,40):
        Y=center(z[f'y{L}'])[:,mask];target=center(z[f'nat{L}'])[mask]
        E=values(dict(zip(arms,Y)),target)
        S=phi99(E);den=E['f0']
        profiles[L]=dict(baseline=g.avg(den),phi={k:ratio(g,v,den)for k,v in S.items()},
               loss={k:ratio(g,v,den)for k,v in E.items()})
    # Interactions in split attention and SwiGLU branches at a fixed background.
    Y={k:v[mask]for k,v in zip(arms,center(z['y40']))};target=center(z['nat40'])[mask]
    E=values(Y,target);den=E['f0']
    interactions={}
    for i,j,name in [(1,2,'selection_value'),(4,8,'gate_up'),(3,12,'attention_mlp')]:
        for b0 in [0,15-i-j]:
            a,h,v,w=[f'f{k}'for k in (b0,b0+i,b0+j,b0+i+j)]
            change=Y[w]-Y[v]-Y[h]+Y[a]
            interactions[name+str(b0)]=dict(gainBeyondSum=ratio(g,E[v]+E[h]-E[a]-E[w],den),
                 normalizedVectorError=ratio(g,mse(change),den))
    # Compare same intervention with one family dropped, never discard a family from the main analysis.
    diffs={k:v for k,v in phi99(E).items()}
    diffs.update(nameQ=E['restoreQ']-E['restoreName'],joint=den-E['restoreName']-E['restoreQ'],
                 history=E['local']-E['dynamic'],past=E['past'],read=E['read'])
    sensitivity={}
    for k,v in diffs.items():
        w0=g.C@v;z0=g.C@den
        loo=(w0.sum()-w0)/(z0.sum()-z0)
        sensitivity[k]=dict(positive=int((w0>0).sum()),min=float(loo.min()),max=float(loo.max()),equalPairs=float(v.mean()/den.mean()))
    slopes={}
    for label,k in [('n','restoreName'),('q','restoreQ'),('joint','f15')]:
        goal=target-Y['f0'];p0=Y[k]-Y['f0']
        z0=g.avg(mse(goal));v=g.avg(mse(p0));u=g.avg((goal*p0).mean((1,2)))
        slopes[label]=dict(aligned=float(2*u/z0),cost=float(v/z0),cos=float(u/np.sqrt(z0*v)))
    save(D/'diagnostics.json',dict(profile=profiles,interaction=interactions,robust=sensitivity,direction=slopes))
    print('checked',g.n,'families',flush=True)
if __name__=='__main__':describe('test1')

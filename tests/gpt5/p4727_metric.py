"""Exploratory local metric in an orthonormal frame of the joint span. Axis order S then C."""
from p4727_score import *
def metric27(tag):
    d=R/tag
    gram=np.load(d/'source.npz')['gram'];basis=np.linalg.cholesky(gram)
    inv=np.linalg.inv(basis)
    y=np.load(d/'stages.npy').astype(float)
    v=np.stack([center(odd(a[:9]))for a in y])
    obs=v@v.swapaxes(-1,-2)
    transform=inv[None,:,None,None,None]
    H=transform@obs@transform.swapaxes(-1,-2)
    err=abs(basis[None,:,None,None,None]@H@basis.transpose(0,2,1)[None,:,None,None,None]-obs).max()
    assert err<1e-7
    np.savez(d/'metric.npz',raw=obs,orthogonal=H,cholesky=basis)
    z=odd(y[-1,:41])
    out={}
    for g,sl in [('old',slice(122)),('fresh',slice(122,None))]:
        vals=z[sl,0];e=measures(vals)
        w=np.vstack([np.ones(len(vals)),boot(len(vals))])
        diff=delta(e);T=diff[:,0]-diff[:,1]
        a=v[-1,sl,0]
        mean,half=a.mean(1),(a[:,0]-a[:,1])/2
        frac=sq(half).sum(0)/(sq(mean).sum(0)+sq(half).sum(0))
        vals0=H[-1,sl,0].sum(1)
        val=np.linalg.eigvalsh(vals0)
        rank=val.sum(-1)**2/sq(val)
        M=delta(pool(w,e))
        null=M[:,8]-M[:,9]
        out[g]=dict(reconstruction=err,minimumEigenvalue=val.min(),medianParticipation=np.median(rank,axis=0),sideFraction=frac,macro=ci(w@T/len(vals)),randomDifference=ci(null),vsRandom=ci(M[:,0]-M[:,1]-null),maxGramCondition=np.linalg.cond(gram[sl]).max())
    write(d/'metric.json',summarize(out));print(tag,out['fresh'])
if __name__=='__main__':
    for tag in MODELS:metric27(tag)

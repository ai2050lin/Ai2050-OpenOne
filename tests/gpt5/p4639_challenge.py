"""Post-opening diagnostics, distinct from pre-registered D predictions."""
from p4639_base import *
from itertools import product
def main():
    check_write(M,1<<26)
    f=np.load(M/'pairs.npz');ix=f['pp'];r=read(M/'design.json')['rows'][::4]
    fam=np.array([o['group']for o in r]);gen=np.array([o['genus']for o in r])
    m=f['tie']&f['clean'];u=np.flatnonzero(m)
    used=set();keep=[]
    for j in sorted(u,key=lambda j:key36(('P4639-disjoint',int(j)))):
        if not used.intersection(ix[j]):
            keep.append(j);used.update(ix[j])
    def describe(q):
        i=ix[q,0];g=gen[i];ff=[fam[i][g==h][0]for h in sorted(set(g))]
        out=dict(n=len(q),families=sorted(set(ff)),species=len(set(ix[q].ravel().tolist())),terms={})
        for k,y in [('increase',f['x14']-f['x0']),*[(a,f[a])for a in ['x0','x8','x14','x20','actual0','actual1']]]:
            h=cluster(ff,cluster(g,y[q]));n=len(h)
            sign=np.array(list(product((-1,1),repeat=n)))
            out['terms'][k]=dict(effect=ci(h),wins=int((y[q]>0).sum()),positiveFamilies=int(sum(h>0)),signP=float((abs(sign@h)>=abs(h.sum())-1e-12).mean()),leave1Min=float((h.sum()-h.max())/(n-1)))
        return out
    out=dict(complete=describe(u),disjoint=describe(keep),keep=np.asarray(keep).tolist())
    # Separate dataset mean from between-plant components under the same family weighting.
    val=np.array([not o['train']for o in r]);group=fam[val]
    a=np.load(M/'matrix.npy')
    d=np.stack([a[:,:,:,0],a[:,:,:,1]-a[:,:,:,0]],axis=3)
    d-=d.mean(-1,keepdims=True)
    S=.5*np.array([[1,1],[1,-1]])
    def components(z):return np.einsum('ia,jb,nabkc->nijkc',S,S,z)
    pred=np.load(M/'pred.npz');h=pred['joint'].reshape(d.shape)
    t0=components(d[val]);pred0=components(h[val])
    def mse(x):return cluster(group,(x*x).sum(-1)/5)
    energy=mse(t0).mean(0);res=t0-cluster(group,t0).mean(0)
    unexplained=mse(res).mean(0)
    out['shares']=(energy/energy.sum((0,1))).tolist()
    out['centerShares']=(unexplained/unexplained.sum((0,1))).tolist()
    out['averagePrior']=(1-unexplained[0,0]/energy[0,0]).tolist()
    out['heldMeanGain']=(1-mse(pred0-t0).mean(0)/unexplained).tolist()
    # Extra oracle for template calibration. Uses now-opened labelled training D responses.
    def evalD(a):
        x=a[val,:,1];gt=d[val,:,1]
        err=cluster(group,((x-gt)**2).sum(-1).mean(1)/5)
        def winners(y):return y[:,:,0].argmax(-1),y.sum(2).argmax(-1)
        u,v=winners(x);j,k=winners(gt)
        return dict(start=int(sum((u==j).ravel())),both=int(((u==j)&(v==k)&(j!=k)).sum()),fp=int(((u!=v)&(j==k)).sum()),rms=np.sqrt(err.mean(0)).tolist())
    offset=(d[~val]-h[~val]).mean(0,keepdims=True)
    out['offset']=evalD(h+offset)
    out['before']=evalD(h)
    # How many actual boundary changes agree across names and questions?
    ans=a[val].argmax(-1);switch=ans[...,0]!=ans[...,1]
    for k,axis in [('acrossName',1),('acrossQuestion',2)]:
        both=switch.all(axis);same=(np.diff(ans,axis=axis)==0).all(-1).squeeze(axis)
        out[k]=dict(total=both.size,any=int(switch.any(axis).sum()),both=int(both.sum()),identical=int((both&same).sum()))
    write(M/'challenge.json',out)
if __name__=='__main__':main()

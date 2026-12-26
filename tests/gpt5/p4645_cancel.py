from p4645_base import *
from p4642_score import ci0
def run(tag):
    check_write(Y,1<<23)
    p=verified45(tag[0]+'drift1')
    q=verified45(tag[0]+'map1')
    a=np.load(p/'effects.npz');doc=read(Y/'panel.json')
    z=np.load(q/'index.npz')
    pairs=z['pairs'][z['test']]
    ids=a['take'];target,donor=pairs[ids].T
    rows=doc['rows'];f=np.array([rows[k]['family']for k in target])
    h=a['micro'];m=a['parts'];y=a['values']
    score=np.load(q/'test.npy')[:,0].argmax(1);ord0=score[ids];ord1=score[ids^1]
    good=(ord0==np.array([rows[k]['gold']for k in target]))&(ord1==np.array([rows[k]['gold']for k in donor]))
    triples=a['triples'];same,other=triples.T
    assert np.array_equal(target[same],target[other])
    assert all(rows[t]['gold']==rows[s]['gold']!=rows[o]['gold']for t,s,o in zip(target[same],donor[same],donor[other]))
    elig=good[same]&good[other]
    sl=np.diff(a['slopes'],axis=2)[:,:,0]
    gain=y[:,:,10]-y[:,:,9]
    dy=gain[:,1:]-gain[:,:1]
    assert abs(m.sum((2,3))-sl).max()<.002
    gross=h[:,:,:,1].sum(2)
    assert np.all(gross>0)
    def summary(v):
        diff=v[:,0]-v[:,1]
        x=v[other]-v[same];ff=f[same]
        return dict(avg=cluster(f,v).mean(0).tolist(),contrast=ci34(f,diff,.05/3),
          mismatch=ci34(ff,x[:,0],.05/3),interaction=ci34(ff,x[:,0]-x[:,1],.05/3),
          eligible=ci0(ff[elig],(x[:,0]-x[:,1])[elig]))
    net=h[:,:,:,2].sum(2)
    c=1-net/gross
    out=dict(n=len(f),families=len(set(f)),pairs=len(same),pairedFamilies=len(set(f[same])),qualified=int(elig.sum()),qualifiedFamilies=len(set(f[same][elig])),
        closure=float(abs(m.sum((2,3))-sl).max()),unit=summary(c),layer=summary(1-abs(h[:,:,:,0]).sum(2)/net),total=summary(1-abs(sl)/abs(m).sum((2,3)).clip(1e-30)),
        codeRatio=summary(h[:,:,:,4].sum(2)/h[:,:,:,3].sum(2).clip(1.e-30)),
        netDrift=summary(abs(sl)),gap=summary(abs(dy)),productAbs=summary(gross),
        driftRMS=cluster(f,sl*sl).mean(0)**.5,
        sameNorm=float(np.mean(a['norm'][same])),otherNorm=float(np.mean(a['norm'][other])))
    out['driftRMS']=out['driftRMS'].tolist()
    # paired log norm, within 20 percent amplitude ratio, diagnostic only
    match=abs(np.log(a['norm'][same]/a['norm'][other]))<=np.log(1.2)
    gap=c[other]-c[same]
    out['balanced']=dict(n=int(sum(match)),families=len(set(f[same][match])),contrast=ci0(f[same][match],(gap[:,0]-gap[:,1])[match]))
    write(Y/(tag+'_cancel.json'),out)
    print(tag,out['unit'],out['pairs'],out['qualified'])
if __name__=='__main__':run(sys.argv[1])


from p4643_base import *
def stats43(a,f):
    # Two half-step increments of slope, in the same t units.
    g=a['parts'];sl=a['slopes'];inc=np.diff(sl,axis=1)
    residual=float(abs(g.sum((2,3))-inc).max());assert residual<.002
    def avg(x):return cluster(f,x).mean(0)
    def ratio(u,v):return interval(cluster(f,u),cluster(f,v))
    def fit(feat):
        out=np.zeros(len(f))
        for h in sorted(set(f)):
            test=f==h;tr=~test
            x=feat-feat[tr].mean(0);x/=np.maximum(feat[tr].std(0),1.e-12)
            y=inc[:,1]-inc[tr,1].mean()
            out[test]=inc[tr,1].mean()+x[test]@np.linalg.solve(x[tr].T@x[tr]+.1*np.eye(x.shape[1]),x[tr].T@y[tr])
        return out
    net=g.sum(2);ab=abs(g).sum((2,3))
    first=net[:,0]
    info=np.stack([first[:,1],first[:,4],first[:,[0,2,5]].sum(1),first[:,[3,6]].sum(1)],1)
    z=dict(zero=np.zeros(len(f)),early=inc[:,0],scalar=fit(inc[:,:1]),path=fit(info))
    mse={k:(p-inc[:,1])**2 for k,p in z.items()}
    mag=avg(abs(net))
    s0=abs(inc)
    y=a['y'];i=np.arange(len(f));u,v=a['colors'].T
    actual=y[i,:,u]-y[i,:,v]
    assert actual.shape==sl.shape
    # Quadratic extrapolation from F(0), F(.5), F'(.5) and two slope variant
    b=actual[:,0];half=actual[:,1];end=actual[:,2]
    forecast=dict(initial=b+sl[:,0],halfLinear=2*half-b,halfTangent=half+.5*sl[:,1],halfQuadratic=half+.5*sl[:,1]+.25*inc[:,0],afterSimpson=b+(sl[:,0]+4*sl[:,1]+sl[:,2])/6)
    logs={}
    for k,w in forecast.items():
        flip=(b>0)!=(end>0);guess=(w>0)!=(b>0)
        logs[k]=dict(rmse=float(np.sqrt(avg((w-end)**2))),flip=int(sum(flip)),hit=int(sum(flip&guess)),fp=int(sum(guess&~flip)))
    out=dict(n=len(f),families=len(set(f)),closure=residual,absSlope=avg(abs(sl)).tolist(),absInc=avg(s0).tolist(),gross=avg(ab).tolist(),cancel=(1-avg(s0)/avg(ab)).tolist(),cancelCI=[ratio(x-y,x)for x,y in zip(ab.T,s0.T)],share=(mag/mag.sum(1,keepdims=True)).tolist(),opposite=ci34(f,inc[:,0]*inc[:,1]<0),moduleReversal=ci34(f,net[:,0,1]*net[:,0,4]<0),driftRMS={k:float(np.sqrt(avg(v))) for k,v in mse.items()},driftGain={k:ratio(mse['zero']-v,mse['zero'])for k,v in mse.items()},pathsOverScalar=ratio(mse['scalar']-mse['path'],mse['scalar']),boundary=logs)
    micro=a['micro']
    scale=np.stack([micro[:,:,:,1].sum(2),micro[:,:,:,2].sum(2),abs(micro[:,:,:,0]).sum(2),abs(micro[:,:,:,0].sum(2))],2)
    flux=avg(scale)
    out['cascade']=flux.tolist()
    out['stepCancel']=(1-flux[:,1:]/flux[:,:-1]).tolist()
    leaders=a['leaders']
    def overlap(a,b):
        return (a[...,None]==b[...,None,:]).any(-1).mean((-1,-2))
    out['halfOverlap']=ci34(f,overlap(leaders[:,0],leaders[:,1]))
    if len(f)==260:
        fam=f[::2]
        p=np.array([j for j in range(len(fam)) if sum(fam==fam[j])>=2])
        q=np.array([np.roll(np.flatnonzero(fam==fam[j]),1)[list(np.flatnonzero(fam==fam[j])).index(j)]for j in p])
        same=overlap(leaders[2*p],leaders[2*p+1]).mean(1)
        other=overlap(leaders[2*p],leaders[2*q+1]).mean(1)
        out['reuse']=dict(n=len(p),families=len(set(fam[p])),same=ci34(fam[p],same),other=ci34(fam[p],other),gain=ci34(fam[p],same-other))
    return out
def main(tag):
    check_write(W,1<<25)
    p=verified(tag[0]+'drift1')
    r=read(A/'panel.json');index=read(p/'index.json');sel=index['sel']
    f=np.array([r[i]['group']for i in sel]);d=np.load(p/'dynamic.npz')
    out=dict(main=stats43(d,f))
    if tag=='qwen':
        post=np.load(p/'orange.npz');rr=read(L/'design.json')['rows'];pairs=read(Z/'probe1/info.json')['panel']
        ff=np.repeat([rr[pairs[i][0]]['group']for i in post['ok']],4)
        out['orange']=stats43(post,ff)
        old=np.load(A/'qdrift1/drift.npz')['slopes']
        out['oldQ']=float(np.max(abs(np.r_[d['slopes'][:,::2],post['slopes'][:,::2]]-old)))
        assert out['oldQ']<.002
    write(W/(tag+'_dynamic.json'),out)
    print(tag,out['main']['cancel'],out['main']['driftRMS'])
if __name__=='__main__':main(sys.argv[1])


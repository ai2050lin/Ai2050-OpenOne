"""Family-weighted diagnostics on fixed replicas. All public score arrays here are target-relative."""
from p4602_fit import *
target=[0,1,3,4,12,13]
protected=[2,5,6,7,8,9,10,11,14,15]
near=[9,10,14,15]
def gap(x):return (x[...,[3,4]]-x[...,[9,10]]).mean(-1)
def rel(a):
    # n, side, role, colors
    return np.stack([a[:,j,perm[j]] for j in range(2)],1)
def dataset(tag):
    dr=sealed();rr=valid62(tag)
    check(D/'plan.json',jsonread(rr.parent/'offline_plan.json')['design']['sealed'])
    doc=material62();pairs=doc['pairs'];n=len(pairs)
    q=np.load(D/'plan.npz')
    base=rel(np.load(dr/'base.npy').reshape(n,1,16,11).repeat(2,axis=1)).astype(float)
    scores=np.stack([rel(s)for s in np.load(rr/'scores.npy')]).astype(float)
    Y=np.array([p['gold']for p in pairs]);Z=np.array([p['new']for p in pairs]);I=np.arange(n)
    def m(s):return s[I,:,:,Z]-s[I,:,:,Y]
    delta=np.stack([m(s)-m(base)for s in scores])
    need(delta.shape==q['oracle'].shape,'dim')
    return pairs,base,scores,Y,Z,delta,q
class Families:
    def __init__(self,pairs,group):
        f=np.array([p['family']for p in pairs]);self.on=np.array([p['group']==group for p in pairs])
        self.idx=[f==g for g in sorted(set(f[self.on]))]
        self.n=n=len(self.idx);r=np.random.default_rng(4602+group)
        self.bs=r.integers(0,n,(8000,n))
        self.exact=n<=12
        self.sg=np.array(list(itertools.product([-1.,1.],repeat=n)))if self.exact else r.choice([-1.,1.],(50000,n))
    def f(self,x):
        return np.array([np.asarray(x)[j].mean()for j in self.idx])
    def avg(self,x):return float(self.f(x).mean())
    def test(self,x):
        a=self.f(x);mu=float(a.mean());ci=np.percentile(a[self.bs].mean(1),[2.5,97.5])
        n=int((abs(self.sg@a/self.n)>=abs(mu)-1e-14).sum());eps=int(not self.exact)
        return dict(mean=mu,ci=ci.tolist(),p=(n+eps)/(len(self.sg)+eps),positive=int((a>0).sum()))
def holm(results):
    h=0
    for m,d in enumerate(sorted(results.values(),key=lambda a:a['p'])):
        h=max(h,min(1.,(len(results)-m)*d['p']));d['adjusted']=h
        d['pass']=bool(h<.05 and d['ci'][0]>0)
    return results
def ranks(x):
    # pairwise ordering, zero-information predictions count 1/2
    i,j=np.triu_indices(4,1)
    return np.sign(x[...,i]-x[...,j])
def forecast(F,d,q):
    proxy=dict(np.load(D/'forecast.npz'))
    ps=dict(zero=np.zeros_like(proxy['role']),**proxy,gradient=q['oracle'][:3,:,:,:12])
    a=d[:3,:,:,:12];g=gap(a);alias=[3,4,9,10]
    out={}
    for j in range(3):
        res={};errs={}
        for name,v in ps.items():
            x=v[j];y=a[j];pred=gap(x);gt=g[j]
            errs[name]=(pred-gt)**2
            res[name]=dict(gapMSE=F.avg(errs[name]),signedAccuracy=F.avg(.5+.5*np.sign(pred)*np.sign(gt)),
                           aliasOrder=F.avg(.5+.5*ranks(x[...,alias])*ranks(y[...,alias])),
                           byRoleMSE=[F.avg(z)for z in np.moveaxis((x-y)**2,-1,0)],
                           trueAliasMSE=F.avg((x[...,[3,4]]-y[...,[3,4]])**2),
                           wrongAliasMSE=F.avg((x[...,[9,10]]-y[...,[9,10]])**2))
        for r in res.values():r['gainZero']=1-r['gapMSE']/res['zero']['gapMSE']
        out[arms[j]]=res
        if j==2:out['primary']=holm({b:F.test(errs[b]-errs['hs8'])for b in ['zero','role','form','emb']})
    return out
def local(F,d,q):
    k=q['oracle'];u=q['norms'];out={}
    shift=np.mean(abs(d[...,near]),axis=-1)
    for j,name in enumerate(arms):
        r=d[j];want=k[j];err=r-want
        out[name]=dict(teach=F.avg(r[...,0]),dose=F.avg(want[...,0]),norm=F.avg(u[j]),normRatio=F.avg(u[j]/u[0]),
            rmse=float(np.sqrt(F.avg(err**2))),teachMAE=F.avg(abs(err[...,0])),teachFraction=F.avg(r[...,0]/want[...,0]),
            true=F.avg(r[...,[3,4]]),wrong=F.avg(r[...,[9,10]]),gap=F.test(gap(r)),
            extraGap=F.avg(r[...,13]-r[...,15]),drift=F.avg(shift[j]),byRole=[F.avg(a)for a in np.moveaxis(r,-1,0)],
            absByRole=[F.avg(abs(a))for a in np.moveaxis(r,-1,0)],protectedTrain=F.avg(abs(r[...,[2,6,7,8]])))
    out['primary']=holm(dict(drift=F.test(shift[1]-shift[2]),specific=F.test(gap(d[2])-gap(d[1]))))
    out['centralRMSE']=float(np.sqrt(F.avg(((d[2]-d[4])/2-k[2])**2)))
    out['evenRMSE']=float(np.sqrt(F.avg(((d[2]+d[4])/2)**2)))
    return out
def count(F,ok,mask):
    v=ok[F.on&mask]
    return dict(both=int(v.all(1).sum()),single=int(v.sum()))
def strong(F,base,scores,gold,new,d):
    orig=base.argmax(-1)
    ok=(orig[:,:,target]==gold[:,None,None]).all((1,2))
    out=dict(eligible=int(ok[F.on].sum()))
    for j in (6,7,8):
        uni=base.copy()
        uni[np.arange(len(new)),:,:,new]+=d[j,:,:,0,None]
        for name,z in [(arms[j],scores[j]),('uniform'+arms[j][6:],uni)]:
            choice=z.argmax(-1);tgt=choice==new[:,None,None];hold=choice==orig
            def both(roles,mat):return mat[:,:,roles].all(-1)
            a=both(target,tgt);h=both(protected,hold)
            valid=a&h;old=both(target[:4],tgt)&both(protected[:8],hold)
            every=np.ones_like(ok)
            def tally(x):return count(F,x,every)
            out[name]=dict(strict=tally(valid),calibrated=count(F,valid,ok),old=tally(old),
                teach=tally(tgt[:,:,0]),latin=tally(both([0,1,12],tgt)),true=tally(both([3,4,13],tgt)),
                allTarget=tally(a),hold=tally(h),near=tally(both([6,7,9,10,14,15],hold)),leaves=tally(both([2,5,8,11],hold)),
                harmRate=F.avg(~hold[:,:,protected]),nearHarm=F.avg(~hold[:,:,[6,7,9,10,14,15]]),leafHarm=F.avg(~hold[:,:,[2,5,8,11]]),
                targetRate=F.avg(tgt[:,:,target]),bothRate=F.avg(valid.all(-1)),trueRate=F.avg(tgt[:,:,[3,4,13]]),
                damagePerRole=[F.avg(~hold[:,:,i])for i in protected],hitPerRole=[F.avg(tgt[:,:,i])for i in target])
    return out
def geometry(F,K,q):
    # Diagnostic, not an independently predicted effect. Compare projected teach and alias contrast.
    v=np.zeros(16);v[[3,4]]=.5;v[[9,10]]=-.5
    def measure(M):
        ix=[2,6,7,8];z=M[:,ix]
        S=M-z@np.linalg.solve(M[np.ix_(ix,ix)],z.T)
        return [S[0,0]/M[0,0],v@S@v/(v@M@v),v@S[:,0]/np.sqrt(S[0,0]*(v@S@v)),
                M[0,6]/np.sqrt(M[0,0]*M[6,6]),.5*v@S[:,0]/S[0,0]]
    data=np.array([[measure(w[np.ix_(ii,ii)]) for ii in perm]for w in K])
    return {**{k:F.avg(u)for k,u in zip(['teachRemain','aliasRemain','alignment','sameLatin','gapFormula'],data.transpose(2,0,1))},
            'absAlignment':F.avg(abs(data[:,:,2])),'ridgeDifference':F.avg(abs(data[:,:,4]-gap(q['oracle'][2])))}
def evaluate(tag):
    pairs,base,scores,Y,Z,d,q=dataset(tag)
    K=np.load(D/'grad1/local/kernel.npy').astype(float)
    out={}
    for group in [85,98]:
        f=Families(pairs,group)
        out[str(group)]=dict(n=int(f.on.sum()),families=f.n,forecast=forecast(f,d,q),local=local(f,d,q),
            strong=strong(f,base,scores,Y,Z,d),geometry=geometry(f,K,q))
    np.savez(D/'relative.npz',delta=d,gaps=gap(d),base=base,top=scores.argmax(-1))
    save(D/'report.json',out)
    print('scored',tag,sha(D/'report.json'))
if __name__=='__main__':evaluate(sys.argv[-1])

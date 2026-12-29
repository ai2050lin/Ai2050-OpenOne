"""Object-level counts and deterministic group bootstrap. Diagnostic not used by predictors."""
from p4715_panel import *
from functools import lru_cache
@lru_cache(None)
def boot(n):
    v=np.random.default_rng(4715).integers(n,size=(4000,n))
    w=np.zeros((4001,n));w[0]=1
    np.add.at(w[1:],(np.arange(4000)[:,None],v),1)
    return w
def ci(x):
    if not np.isfinite(x).all():return None
    return [float(x[0]),*np.quantile(x[1:],[.025/3,1-.025/3]).tolist()]
def mean(a):
    if len(a)<2:return None
    return ci(boot(len(a))@a.reshape(len(a),-1).mean(1)/len(a))
def verify15(kind,tag):
    f=R/kind/tag[0]
    old.verify(R/(kind+'_seal.json'))
    assert read(f/'plan.json')['seal']==sha(R/(kind+'_seal.json'))
    assert max(read(f/'audit.json').values())<.005
    for file,h in read(f/'done.json').items():assert sha(f/file)==h
    return f
def natural15(d,ix):
    ans=d['single'][ix].argmax(-1);m=len(ans)
    stable=(ans[:,:,0]==ans[:,:,1]).all(1)
    diff=stable&(ans[:,0,0]!=ans[:,1,0])
    same=stable&~diff
    sel=np.array([0,1,1,0,1,0,0,1])
    tgt=ans[:,sel,0];alt=ans[:,1-sel,0]
    choices=d['name'][ix].argmax(-1)
    order=[d['controls'][ix,:,0],d['label'][ix],d['controls'][ix,:,1]]
    items={};correct=[]
    for j,(k,x)in enumerate(zip(('direct','label','ordinal'),order)):
        win=x.argmax(-1);a=win==tgt;b=win==alt
        correct.append(a)
        ok=a[diff];bad=b[diff]
        net=ok.astype(int)-bad
        D=diff.sum()
        marg=(np.take_along_axis(x,tgt[:,:,None],-1)-np.take_along_axis(x,alt[:,:,None],-1))[:,:,0]
        result=dict(color=mean(ok),net=mean(net),margin=mean(marg[diff]),
            outcomes=[int(z.sum())for z in (ok,bad,~(ok|bad))],stableSame=mean(a[same]),
            histogram=np.bincount(win.flatten(),minlength=11).tolist(),
            sameBoth=int((a.all(1)&same).sum()))
        if j:
            right=choices[:,:,j-1]==sel
            r=right[diff]
            result.update(name=mean(r),nameAll=mean(right),nameOK=int(r.sum()),nameBoth=int(right.all(1)[diff].sum()),
                conditional=[[int((c&v).sum())for v in (ok,bad,~(ok|bad))]for c in (r,~r)],
                directNameGood=int((r&correct[0][diff]).sum()),failDespiteBoth=int((r&correct[0][diff]&~ok).sum()),
                assignment=[[float(right[:,i::4].mean()),float(a[diff,i::4].mean())]for i in range(4)] if D else [])
        items[k]=result
    strict=diff&correct[0].all(1)&(choices==sel[None,:,None]).all((1,2))
    for a in order[1:]:
        win=a.argmax(-1)
        strict&=(win==tgt).sum(1)>(win==alt).sum(1)
    passed=bool(strict.sum()>=20 and all(items[k]['net'][1]>0 for k in items)and
                all(items[k]['name'][1]>.5 for k in ('label','ordinal')))
    items.update(n=m,diff=int(diff.sum()),same=int(same.sum()),strict=int(strict.sum()),passed=passed,
                 masks={k:np.where(v)[0].tolist()for k,v in [('qualified',strict),('different',diff),('same',same)]},
                 pref=ans.tolist())
    return items
def calibrate(tag):
    f=verify15('cal',tag)
    d=dict(np.load(f/'natural.npz'))
    out={k:natural15(d,i)for k,i in [('train',slice(0,N)),('test',slice(N,2*N))]}
    write(R/f'{tag}_behavior.json',out)
    v=out['test']
    print(tag,'test different/same/strict',v['diff'],v['same'],v['strict'])
    for key in ('direct','label','ordinal'):
        print(key,v[key]['outcomes'],v[key].get('nameOK'),v[key].get('conditional'),v[key].get('failDespiteBoth'))
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:calibrate(tag)

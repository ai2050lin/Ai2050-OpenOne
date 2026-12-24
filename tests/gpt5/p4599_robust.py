"""Descriptive sensitivity checks for the post-hoc mechanism approximation."""
from p4599_account import *
def robustness():
    d,z,chk=getlaw();rr=material()
    gold=np.array([u['gold']for u in rr]).reshape(-1,2)
    f=np.array([u['family']for u in rr[::2]])
    y=center(z['y']);ref=y[0];labels=ref.argmax(-1)
    main=np.arange(len(f))<345
    data={}
    for name,mask in [('main',main),('correct',main&(gold==labels).all(1)),('different',main&(labels[:,0]!=labels[:,1])),('same',~main)]:
        g=Family(f[mask])
        base=mse(ref[mask]-y[1,mask])
        results={}
        for k,u in zip(lawarms,y):
            new=u[mask]
            loss=mse(ref[mask]-new)
            a=g.C@loss;b0=g.C@base
            loo=1-(a.sum()-a)/(b0.sum()-b0)
            results[k]=dict(gain=reg(g,loss,base),positive=int((b0>a).sum()),loo=[float(loo.min()),float(loo.max())],
                both=int((new.argmax(-1)==labels[mask]).all(1).sum()),correct=int((new.argmax(-1)==gold[mask]).all(1).sum()))
        data[name]=dict(n=int(mask.sum()),families=g.n,models=results)
        print(name,results['freeCoupled'])
    data['case25']={k:dict(choices=[HUES[i]for i in u[25].argmax(-1)],gap=(u[25,:,9]-u[25,:,10]).tolist())for k,u in zip(lawarms,y)}
    save(D/'sensitivity.json',data)
def factors(tag):
    dr=valid99(tag)
    p=jsonread(dr.parent/'offline_plan.json')
    for k,v in p['design']['extra'].items():check(D/k,v)
    z=np.load(dr/'terms.npz');need(max(z['checks'])<.0005,'replay')
    f=np.array([u['family']for u in material()[::2]])
    den=np.load(D/'law1/local/decomposition.npz')['den'].astype(float)[:,:,0]
    data={}
    for name,mask in [('main',np.arange(len(f))<345),('same',np.arange(len(f))>=345)]:
        g=Family(f[mask]);data[name]={}
        for j,label in enumerate(['name','question']):
            e=z['errors'][:,:,j][:,mask].astype(float);c=z['common'][:,:,j][:,mask].astype(float)
            b0=den[mask,j];out={}
            out['gain']=[reg(g,v,b0)for v in e]
            out['meanDrift']=[ratio(g,v,b0)for v in c]
            out['remove']={str(k):ratio(g,e[15-k]-e[15],b0)for k in (1,2,4,8)}
            for k,ref in [(0,'freeLinear'),(15,'freeCoupled')]:
                ref0=jsonread(D/'account.json')[name]['recovery'][ref]
                need(abs(out['gain'][k][0]-ref0[label][0])<.0005,'cross-check')
            data[name][label]=out
            print(name,label,np.round(np.array(out['gain'])[:,0],4))
    save(D/'factors.json',data)
if __name__=='__main__':
    if sys.argv[-1]=='law':robustness()
    else:factors(sys.argv[-1])

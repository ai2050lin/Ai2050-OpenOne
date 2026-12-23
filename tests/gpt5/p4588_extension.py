"""Exploratory family cross-fitting using the same estimators after seeing the aggregate results."""
from p4588_forecast import *
def metrics(y,t,emb):
    a=(y-t)**2;b=t*t;u=(emb-t)**2
    def score(x):
        num=x.mean((1,2));den=b.mean((1,2))
        w=np.vstack([np.ones(n)/n,weights])
        return ci((w@num)/(w@den))
    wt=np.array([1/(pc==v).sum()for v in pc])[:,None,None]
    return dict(gain=score(b-a),vsEmb=score(u-a),control=float(1-(wt*a).sum()/(wt*b).sum()),perForm=(1-a.sum((0,2))/b.sum((0,2))).tolist(),sameSign=float((t[:,0]*t[:,1]>0).mean()),both=float(((t*y>0).all(1)).mean()),crossSign=float((t*y[:,::-1]>0).mean()))
def extension():
    check88();s=center11(oldscore())[:,:,:,0]
    base=s[:,:,:,0,0]
    cols={k:s[:,:,:,0,ARMS.index(k)]-base for k in ['KV','K','V']}
    cols.update(natural=s[:,:,:,1,0],joint=cols['KV']-cols['K']-cols['V'])
    raw=np.load(D/'edge1/local/scores.npz')
    h=np.full((N,2,2,11,11),np.nan);h[tuple(raw['idx'].T)]=raw['y']
    f,g,v,c,_,_,_,cut,*_=np.moveaxis(center11(h),3,0)
    edge=dict(G=f-g,S=f-v,J=f-g-v+c,early=f-cut)
    groups=np.repeat(fam,2)
    mat={'old':cols,'edge':edge};savep={};report={}
    old=np.load(D/'forecast.npz')
    for k,fun in kernelsets():
        for j in range(2):
            ker=fun(j,0)
            for label,targets in mat.items():
                rows=np.arange(2*N)if label=='old' else np.sort(np.ravel(np.array(sel['used'])[:,None]*2+np.arange(2)))
                t=np.stack(list(targets.values()),3).reshape(N*2,-1)
                pred=np.full((2,N*2,len(targets)*11),np.nan)
                for field in ff:
                    tr=rows[groups[rows]!=field];te=rows[groups[rows]==field]
                    rhs=t[tr]
                    fit=la.solve(ker[np.ix_(tr,tr)]+np.eye(len(tr)),rhs-rhs.mean(0),assume_a='pos')
                    est=ker[np.ix_(te,tr)]@fit+rhs.mean(0)
                    pred[:,te]=est.reshape(len(te),2,-1)[:,[j,1-j]].transpose(1,0,2)
                for i,how in enumerate(['same','swap']):
                    z=pred[i].reshape(N,2,len(targets),11)
                    for m,name in enumerate(targets):
                        key=k+'_'+how+'_'+name
                        arr=savep.setdefault(key,np.empty((n,2,2)))
                        arr[:,:,j]=dec(z[:,:,m])[2]
                        if key in old:need(np.allclose(old[key][:,:,j,0],arr[:,:,j],atol=1e-8,rtol=0),'recalc')
        print(clock(),k,flush=True)
    for name,target in {**cols,**edge}.items():
        truth=dec(target)[2];savep['truth_'+name]=truth
        report[name]={}
        for how in ['same','swap']:
            suf='_'+how+'_'+name
            report[name][how]={k:metrics(y,truth,savep['emb'+suf])for k,y in [(key[:-len(suf)],val)for key,val in savep.items() if key.endswith(suf)]}
        print(name,np.round([report[name]['swap'][k]['gain'][0]for k in report[name]['swap']],3),report[name]['swap']['hs8']['sameSign'])
    np.savez(D/'extension.npz',**savep);save(D/'extension.json',report)
if __name__=='__main__':
    with threadpool_limits(limits=4):extension()

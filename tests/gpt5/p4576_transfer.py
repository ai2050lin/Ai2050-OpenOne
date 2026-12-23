"""Exploratory after viewing native results. Cross-family diagnosis within the new templates."""
from p4576_analyze import *
def fit():
    rows=np.arange(n)
    groups=np.repeat(fam,4)
    folds=np.array_split(np.random.default_rng(4576).permutation(np.unique(fam)),5)
    targets=[]
    for tag in ['bf','fp']:
        s=np.load(D76/(tag+'.npz'))['score'].astype('f8')
        targets.append(center(2*(s[:,1:5:2]-s[:,2:5:2])))
    Y=np.stack(targets,1).reshape(n,-1)
    forecasts={key:np.zeros_like(Y) for key in ['mean','formFrame','h8','h12','final12','pair12']}
    for i in [8,12]:
        raw=load76('up'+str(i))[1336:]
        gram=np.stack([x@x.T for x in raw.transpose(1,0,2)]).astype('f8')
        for f in folds:
            j=rows[np.isin(groups,f)]
            k=rows[~np.isin(groups,f)]
            need(not set(groups[j])&set(groups[k]),'families')
            offset=Y[k].mean(0)
            baseline=np.stack([Y[k[k%4==u]].mean(0)for u in range(4)])
            forecasts['mean'][j]=offset
            forecasts['formFrame'][j]=baseline[j%4]
            mu=gram[:,:,k].mean(2)
            y=gram-mu[:,:,None]-mu[:,None,:]+mu[:,k].mean(1)[:,None,None]
            sd=np.sqrt(y.diagonal(axis1=1,axis2=2).clip(min=1e-9))
            K=y/(sd[:,:,None]*sd[:,None,:])
            a=K.mean(0)
            def predict(mat):
                return mat[np.ix_(j,k)]@la.solve(mat[np.ix_(k,k)]+np.eye(len(k)),Y[k]-offset,assume_a='pos')+offset
            forecasts['h'+str(i)][j]=predict(a)
            if i==12:
                forecasts['final12'][j]=predict(K[1])
                forecasts['pair12'][j]=predict((K[0]+K[1]+K[0]*K[1])/3)
    def metrics(a):
        e=(Y-a).reshape(n,2,2,11)
        v=Y.reshape(n,2,2,11)
        return mse(e),mse(v),mse(e[::2]-e[1::2]),mse(v[::2]-v[1::2])
    result={}
    for key,pred in forecasts.items():
        loss,base,diff,db=metrics(pred)
        prior=metrics(forecasts['formFrame'])
        def gain4(s,t):return (1-s.mean(0)/t.mean(0)).tolist()
        def advantage(u,v):
            w=(u-v).reshape(N,-1,2,2).mean(1)
            return np.array(bs(w)).reshape(2,2,3).tolist()
        result[key]=dict(gain=gain4(loss,base),change=gain4(diff,db),
           vsTemplate=advantage(prior[0],loss),changeVsTemplate=advantage(prior[2],diff))
        print(key,np.round(result[key]['gain'],4).ravel(),np.round(result[key]['change'],4).ravel(),flush=True)
    save(A76/'transfer.json',dict(code=sha(Path(__file__)),folds=[list(map(str,f))for f in folds],result=result))
if __name__=='__main__':
    with threadpool_limits(limits=4):fit()

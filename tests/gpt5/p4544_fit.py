"""Per-head forward selection by conditional squared-error reduction on the dev covariance."""
from p4544_learn import *
def run(d,store):
    data=np.load(D/'learn/local/moments.npz');M=data['mom']
    ids,w=dev()
    require(np.array_equal(ids,data['ids'])and np.array_equal(w,data['weights']),'data')
    mean=M[:,:,:128,128]/M[:,:,128:,128]
    cov=(M[:,:,:128,:128]-M[:,:,:128,128:]*mean[:,:,:,None].transpose(0,1,3,2)).sum(0)
    coefs=[];intercepts=[];coords=[];summary=[]
    rng=np.random.default_rng(4544)
    for i,H in enumerate(cov):
        ridge=1e-5*np.trace(H)/128
        G=H+np.eye(128)*ridge;T=H.sum(1)
        resid=G.copy();y=T.copy();chosen=[]
        for j in range(16):
            s=y**2/resid.diagonal().clip(1.e-18)
            s[chosen]=-1
            c=int(s.argmax());chosen.append(c)
            direction=resid[:,c]/resid[c,c]**.5
            y-=direction*y[c]/resid[c,c]**.5
            resid-=np.outer(direction,direction)
        random=rng.choice(128,16,False).tolist()
        coords.append([chosen,random])
        coef=[];intercept=[]
        for key,idx in [('lag',[]),('top',chosen),('random',random)]:
            v=np.zeros(128)
            if idx:v[idx]=np.linalg.solve(G[np.ix_(idx,idx)],T[idx])
            coef.append(v);intercept.append(mean[:,i]@(1-v))
            summary.append(dict(head=i,model=key,R=1-(1-v)@H@(1-v)/H.sum(),variance=H.sum(),
                indices=' '.join(map(str,idx)),absoluteMax=np.abs(v).max()))
        coefs.append(coef);intercepts.append(intercept)
    vals=dict(coef=np.array(coefs),bias=np.array(intercepts),idx=np.array(coords),counts=data['counts'])
    require(np.isfinite(vals['coef']).all()and vals['idx'].shape==(40,2,16),'finite')
    pack(d,'qk.npz',vals,store);check41(d,'fit.csv',summary,store)
    print(vals['counts'],[round(np.mean([r['R']for r in summary if r['model']==m]),4)for m in ['top','random']])
if __name__=='__main__':
    calc(protocol('fit',dict(LEARN,cuda=False),['learn','fit'],['learn']),run)

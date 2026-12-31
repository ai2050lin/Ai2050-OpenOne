"""Exploratory held-out forward projections; never fit on T. RRR from object span with optional shared input axes."""
from p4804_lock import *
def rrr(x,y,h,ranks):
    # Centered ridge with trace-relative penalty. Right singular subspace of fitted responses.
    mu=y.mean(0);a=y-mu;b=x-x.mean(0)
    K=b@b.T;scale=max(np.trace(K)/len(x),1e-10)
    inv=np.linalg.inv(K+.1*scale*np.eye(len(K)))
    fit=(K@inv)@a
    pred=((h-x.mean(0))@b.T@inv)@a
    lam,U=np.linalg.eigh(fit@fit.T)
    V=(U[:,-max(ranks):].T@fit)/np.sqrt(np.maximum(lam[-max(ranks):,None],1e-15))
    return np.stack([(pred@V[-k:].T)@V[-k:]+mu for k in ranks])
def compare(X,Y,d,N,layer,endpoint):
    # X: [object-form, feature], Y: [object-form, task, unit]
    ranks=[2,8,24]
    tr=np.array([r['obj']for r in d['rows'][::3]if r['split']=='D'and r['form']<2])
    fit=np.array([r['seq']//3 for r in d['rows'][::3]if r['split']=='D'and r['form']<2])
    test=np.array([r['seq']//3 for r in d['rows'][::3]if r['split']=='T'and r['form']==2])
    T=Y[test];mu=Y[fit].mean(0);den=((T-mu)**2).sum()
    for mode in ['common','joint','separate']:
        def go(i,j):
            x,y,h=X[i],Y[i],X[j]
            if mode=='common':
                p=rrr(x,y.mean(1),h,ranks)
                return p[:,:,None,:]+y.mean(0)-y.mean((0,1))
            if mode=='joint':
                return rrr(x,y.reshape(len(y),-1),h,ranks).reshape(len(ranks),len(j),3,-1)
            return np.stack([rrr(x,y[:,k],h,ranks)for k in range(3)],2)
        cv=np.zeros(len(ranks));den_cv=0
        for k in range(4):
            i,j=fit[tr%4!=k],fit[tr%4==k]
            cv+=((go(i,j)-Y[j])**2).sum((1,2,3))
            den_cv+=((Y[j]-Y[i].mean(0))**2).sum()
        best=int(cv.argmin());p=go(fit,test)[best]
        N[f'{layer}_{endpoint}_{mode}']=p.astype('float32')
        def residual(z):return z-z.mean(0,keepdims=True)-z.mean(1,keepdims=True)+z.mean((0,1),keepdims=True)
        def r2(z,q):return float(1-(z-q).ravel().dot((z-q).ravel())/max((z*z).sum(),1e-16))
        yield dict(layer=layer,target=endpoint,mode=mode,rank=ranks[best],cv=1-cv[best]/den_cv,n=len(test),skill=1-((p-T)**2).sum()/den,
                   centered=r2(T-T.mean(0),p-p.mean(0)),interaction=r2(residual(T),residual(p)),
                   **{tag:r2(T[:,k]-mu[k],p[:,k]-mu[k])for k,tag in enumerate(['color','use','category'])})
def predict():
    d=read(R/'test.json');f=np.load(R/'base/trace.npz');ys={};act=[];N={};table=[];rows=[]
    for j in range(20,26):
        l=str(j);a=d['heads'][l];w=getW(f'model.layers.{j}.self_attn.o_proj.weight').T.reshape(32,128,-1)
        nm=f['name'+l];mass=f['mass'+l].sum(-1)
        for h in a['heads']:
            # preserves all norms in output space without storing redundant zero directions
            act.append(nm[:,h]@np.linalg.cholesky(w[h]@w[h].T))
        for h in range(32):
            row=dict(layer=j,head=h,role='read'if h in a['heads']else 'matched'if h in a['controls']else 'other',score=a['score'][h])
            for k,task in enumerate(['color','use','category']):
                ix=[x['seq']for x in d['rows']if x['form']==2 and x['split']=='T'and x['kind']==task]
                row[task]=mass[ix,h].mean();row[task+'Write']=np.linalg.norm(nm[ix,h]@w[h],axis=1).mean()
            rows.append(row)
    atlas.mkdir(exist_ok=True,parents=True);save(atlas/'heads.csv',rows)
    ys['edge']=np.concatenate(act,1)
    for l in ('25','35'):
        gu=f['gu'+l]
        for i,k in enumerate(['gate','up']):
            ys[k+l]=gu[:,np.array(d['units'][l]['ids'])+i*13696]
    for key in ('h0','h8','h14','h20'):
        x=f[key][0,::3].astype(float)
        for k,y in ys.items():table.extend(compare(x,y.reshape(len(x),3,-1).astype(float),d,N,key,k))
    save(atlas/'predict.csv',table);np.savez(R/'prediction.npz',**N)
    print('ok',len(table))
if __name__=='__main__':predict()

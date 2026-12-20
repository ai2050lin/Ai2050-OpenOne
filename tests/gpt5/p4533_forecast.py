"""Forecast labels switched on both sides. Never use a target's hidden query to forecast it."""
import p4524_base
from p4533_surfaces import *
from scipy.optimize import minimize
def fit33(X,y):
    n,g,d=X.shape
    # Center within the choice set. Standardize on dev only, including the penalty.
    X=X-X.mean(1,keepdims=True);s=np.maximum(1e-6,X.std((0,1)))
    A=(X/s).reshape(-1,d)
    def fun(w):
        Z=(A@w).reshape(n,g)
        loss=(logsumexp(Z,axis=1)-Z[np.arange(n),y]).sum()+5*(w@w)
        p=np.exp(Z-logsumexp(Z,axis=1,keepdims=True));p[np.arange(n),y]-=1.
        return loss,A.T@p.ravel()+10*w
    res=minimize(fun,np.zeros(d),method='L-BFGS-B',jac=True,options=dict(maxiter=400,ftol=1.e-12,gtol=1.e-6))
    grad=float(abs(res.jac).max())
    need(res.success and grad<.05,'fit '+str((res.message,grad)))
    return res.x/s,float(res.fun),grad
def labels33(a,m):
    # Called only with the development subset before forecasts are committed.
    u=m['u'];n=len(a);i=np.arange(n)
    F=panel28(F32)['native']
    truth=[]
    for k in range(3):
        L=F[k][np.ix_(a,u[k,a].ravel())]
        logp=L-np.logaddexp(0.,logsumexp(L,axis=0))
        truth.append(logp.reshape(n,n,2)[i,i].min(1))
    _,meta=samples29();P=meta['obs'][a,:,:,:11].astype(float);gold=meta['gold'][a]
    own=P[i,:,:,gold].copy();P[i,:,:,gold]=-np.inf
    natural=(own-P.max(3)).min(2)
    return np.stack([truth,natural.T],-1)
def masks33(keys):
    return dict(lex=np.array([any(k.startswith(v+'_')for v in SPELL32+['spelling','prefix','suffix']) for k in keys]),
       span=np.array([any(k.startswith(v+'_')for v in ['span12','span20','mean']) for k in keys]),
       mixed=np.ones(len(keys),bool))
def ridge33(A,Y,T):
    loc=A.mean(0);scale=np.maximum(.0001,A.std(0))
    B=(A-loc)/scale
    w=np.linalg.solve(B.T@B+10*np.eye(len(loc)),B.T@(Y-Y.mean(0)))/scale[:,None]
    return (T-loc)@w+Y.mean(0),np.vstack([Y.mean(0)-loc@w,w])
def forecast33(q,log):
    m=panel28(M33);s=panel28(A33);r=readcsv16(M31)
    d,e=SIDES33;a,b=panels33(m,d);i,j=panels33(m,e)
    X=s[d+'X'];Z=s[e+'X'];Y=s[d+'Y'];T=s[e+'Y'];dx=s[d+'L']
    rows=[];cases=[];pan={};N=list(s['Lkeys']).index('native')
    prices=s[e+'L'];y=labels33(a,m);klist=np.arange(3)
    for h,key in enumerate(s['Lkeys']):
        pan[str(key)]=prices[:,:,:,h].copy()
    sg=m['gen'][i,None]==m['gen'][j]
    pan['genusLex']=pan['spelling']+1000.*sg[None,:,:]
    pan['medianPositive']=np.stack([np.broadcast_to(row,(len(i),2)) for row in np.repeat(np.median(y,axis=1),2,axis=0)])
    for name,cols in masks33(s['Xkeys']).items():
        take=masks33(s['Ykeys'])[name]
        W=np.empty((6,len(i),len(j)));positive=np.empty((6,len(i),2))
        for v in range(2):
            view=2*klist+v;test=2*klist+1-v
            A=X[view][:,:,:,cols].reshape(3*len(a),len(b),-1)
            dev=dx[test,:,:,N].reshape(3*len(a),len(b))
            need((np.diff(np.sort(dev,axis=1)[:,-2:],axis=1)>1e-7).all(),'unique dev')
            w,loss,grad=fit33(A,dev.argmax(1))
            W[view]=Z[view][:,:,:,cols]@w
            pan[name+'w'+str(v)]=w
            rows.append(dict(method=name,visible=v,dimensions=len(w),loss=loss,gradient=grad,positiveColumns=int(take.sum())))
            for t in klist:
                h=cell33(t,v)
                # Each lookup uses one panel. Do not compare across folds for prospective use.
                positive[h],weights=ridge33(Y[h][:,take],y[t],T[h][:,take])
                pan[name+'ridge'+str(h)]=weights
        pan[name]=W;pan[name+'Positive']=positive
        log(name,len(rows),6)
    keys=NAMES33+['genusLex','lex','span','mixed']
    for name in keys:
        for h,V in enumerate(pan[name]):
            p=V.argmax(1);ties=V.max(1)-np.partition(V,-2,axis=1)[:,-2]<=1e-7
            for t,g in enumerate(i):
                cases.append(dict(method=name,code=r[g]['code'],held=ROLE32[h//2],visible=['taxon','alias'][h%2],
                   prediction=r[j[p[t]]]['code'],tie=bool(ties[t]),same=bool(sg[t,p[t]])))
    archive20(F33,**pan)
    return dict(methods=keys,positive=['median','lex','span','mixed'],devN=len(a),devChoices=len(b),testChoices=len(j),
         limit='Forecast is for opposite background name, independently per support choice and rival view. Prior parameters from development. No hidden positive, opposite rival or color output in that panel. Genus only in privileged metadata baseline. Historical results previously exposed.'),cases,rows
if __name__=='__main__':stage33(F33,forecast33,SPEC33['method']+' '+SPEC33['positive'],[M33,A33],['p4533_surfaces.py'])

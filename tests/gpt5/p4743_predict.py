"""Old P4742 calibration only. Never load new suffix states or scores."""
from p4743_panel import *
def dot(a,b):return (a*b).sum(-1)
def norm(a):return np.sqrt(dot(a,a))
def cos(a,b):return dot(a,b)/np.maximum(norm(a)*norm(b),1e-12)
def response(a,b):
    return np.stack([cos(a,b),dot(a,b)/5,dot(b,b)/5,dot(a,a)/5],1)
def metadata(rows):
    def lex(r):return {r['ids'][j]for j in r['N']}
    def overlap(a,b):return len(lex(a)&lex(b))/len(lex(a)|lex(b))
    return np.array([[r['domain']=='plant',r['form'],len(r['N']),len(rows[i^4]['N']),len(rows[i^2]['N']),len(rows[i^6]['N']),
                    r['family']==rows[i^4]['family'],overlap(r,rows[i^2]),overlap(r,rows[i^4]),overlap(rows[i^2],rows[i^6])]for i,r in enumerate(rows)],float)
def geom(x):
    i=np.arange(x.shape[1]);Z=[]
    for v in x:
        a=v-v[i^4];b=a[i^2];u=v-v.mean(0)
        Z.extend([cos(a,b),cos(a,b)**2,np.log1p(norm(a)),np.log1p(norm(b)),cos(u,u[i^2]),
                  cos(u,u[i^4]),cos(u,u[i^6]),cos(a,u),cos(b,u),cos(a,b)*np.log1p(norm(a))])
    return np.nan_to_num(np.stack(Z,1)).astype(float)
def ridge(x,y,q):
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-5]=1
    x=(x-mu)/sd;q=np.clip((q-mu)/sd,-4,4)
    return y.mean(0)+q@np.linalg.solve(x.T@x+150*np.eye(x.shape[1]),x.T@(y-y.mean(0)))
def predict(tag,rows,fs):
    d=old/tag;r=read(old/f'{tag}.json')['rows']
    scores=dict(zip(read(d/'arms.json'),center(np.load(d/'scores.npz')['logits'].astype(float))))
    y=response(scores['nat']-scores['dropLate'],scores['alias']-scores['dropLate'])
    ey=np.load(d/'early.npz');X=metadata(r);Q=metadata(rows)
    preds={};train=[];features={}
    for k in [0,8,14]:
        key='hs'+str(k);features[key]=(geom(ey[key]),geom(fs[k]))
    # Hold out all old pairs with any shared name in the test fold.
    for f in range(4):
        test=np.arange(len(rows))//16%4==f
        names={x['name'].casefold()for x,m in zip(rows,test)if m}
        use=np.array([x['name'].casefold()not in names for x in r]).reshape(-1,8).all(1).repeat(8)
        train.append(use)
        def apply(key,x,q):
            pred=ridge(x[use],y[use],q[test])
            pred[:,0]=np.clip(pred[:,0],-1,1);pred[:,2:]=np.maximum(pred[:,2:],0)
            if key not in preds:preds[key]=np.zeros((len(rows),4))
            preds[key][test]=pred
        apply('lex',X,Q)
        for key,(x,q)in features.items():apply(key,np.c_[X,x],np.c_[Q,q])
    return dict(**preds,trainMask=np.stack(train),**{'geo'+k:q for k,(x,q)in features.items()})

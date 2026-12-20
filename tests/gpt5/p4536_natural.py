"""Which real answers are possible? Separate twelve correct answers, two-hue ranking and item order."""
import p4524_base
from p4536_base import *
N36=R36/'natural'
EPS36=1e-7
def sign36(x):return (x>EPS36).astype(int)-(x< -EPS36).astype(int)
def x36(Y,p):
    c,d=p['c'],p['d']
    return np.stack([Y[t,:,:,c]-Y[t,:,:,d]for t in p['triple'].T],-1)
def cuts36(X):
    a,b,k=X.transpose(3,0,1,2)
    return a-b,(a+b)*.5-k,np.stack((a-k,b-k),-1)
def groups36(m,p,s):
    ia=np.flatnonzero(p[s]);i,j,k=p['triple'][ia].T
    uid,ii,cnt=np.unique(np.stack([i,j,p['d'][ia]],1),axis=0,return_inverse=True,return_counts=True)
    gen,loc,g=np.unique(m['gen'][i],return_index=True,return_inverse=True)
    family=m['family'][i[loc]]
    coeff=1./cnt[ii];coeff/=np.bincount(g,weights=coeff)[g]
    def agg(a):
        t=a.reshape(len(g),-1)
        v=np.stack([np.bincount(g,weights=coeff*z)for z in t.T],axis=-1)
        return v.reshape(len(gen),*a.shape[1:])
    need(np.allclose(agg(np.ones(len(g))),1),'weights')
    W=draw14(family);W=W/W.sum(1,keepdims=True)
    return ia,gen,family,agg,W,coeff
def natural36(q,log):
    m=panel28(M34);p=panel28(M36);e=panel28(E34);b=panel28(B35)
    X=x36(e['Y'],p);D,H,R=cuts36(X);sign=sign36(D);a=p['triple']
    raw=b['normal'].reshape(-1,4).all(1)[a].all(1)
    upper=b['any0'].reshape(-1,4).all(1)[a].all(1)
    stats=dict(original=raw,ceiling=upper,two=(sign36(X)==[1,1,-1]).all((1,2,3)),
        BothOverC=(sign36(R)>0).all((1,2,3)),center=(sign36(H)>0).all((1,2)),
        itemStable=(sign.sum((1,2)).__abs__()==4),tie=(sign==0).any((1,2)),
        sameOrder=(sign[:,:,0]*sign[:,:,1]==1).all(1),
        acrossName=(sign[:,0]*sign[:,1]==1).all(1),reverse=(sign[:,0]*sign[:,1]==-1).all(1))
    stats['joint']=stats['BothOverC']&stats['itemStable']
    stats['bothReverse']=stats['BothOverC']&stats['reverse']
    need((~raw|upper).all()and not upper[p['primary']].any(),'feasibility')
    cases=[];rows=[]
    for s in book(M36)['scopes']:
        t,g,f,agg,W,w=groups36(m,p,s)
        for key,v in stats.items():
            z=agg(v[t]);u=t[v[t]];row=dict(scope=s,measure=key,raw=len(u),total=len(t),activeGenera=int((z>0).sum()),activeFamilies=len(set(f[z>0])))
            ci21(row,'rate',W@z);rows.append(row)
    for u in range(len(a)):
        cases.append(dict(index=u,**{k:bool(v[u])for k,v in stats.items()},x=json.dumps(X[u].round(9).tolist(),separators=(',',':'))))
    archive20(N36,X=X,D=D,H=H,R=R,**stats);log('actual',len(a),len(a))
    return dict(bounds=check35(B35),truth=check34(E34),rule='Raw triple count and genus-balanced after reducing replicate Cs per AB,d. Actual/upper use original full-vocabulary checks. Others use c vs d only. BothOverC = both A and B score above C for both names and orders. Stable means one unchanging strict A/B order. acrossName only requires matching order by question.'),cases,rows
if __name__=='__main__':stage36(N36,natural36,SPEC36['panel'],[M36],['p4536_panel.py','p4535_bounds.py'])

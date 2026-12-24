from p4592_third_seal import *
def predictor():
    guard()
    first=cent(tables('dev')[0])
    i,j=np.indices((6,6));seen=(i<3)|(j<3)
    e=np.eye(6);f=np.array([1,-1,-1,1,1,-1])
    form=np.concatenate([e[i],e[j],(f[i]*f[j])[...,None]],-1)
    full=np.concatenate([form,e[i]*f[j,None],e[j]*f[i,None]],-1)
    def ls(v):
        p=v[~seen]@np.linalg.pinv(v[seen])
        need(abs(v[~seen]-p@v[seen]).max()<1e-9,'estimable')
        return p.T
    def flat(z,mask):return (z-z[:,:1,:1])[:,mask].transpose(0,2,1).reshape(len(z),11,-1)
    X=flat(first,seen).reshape(24,22,27);Y=flat(first,~seen).reshape(24,22,9)
    xx=X.transpose(0,2,1)@X;xy=X.transpose(0,2,1)@Y
    def ridge(l,cv):
        return np.linalg.solve(xx.sum(0)-(xx if cv else 0)+l*(23 if cv else 24)*22*np.eye(27),xy.sum(0)-(xy if cv else 0))
    grid=penalties+[10.,30.,100.,300.]
    loss=[float(np.mean((Y-X@ridge(l,True))**2)) for l in grid]
    lam=grid[np.argmin(loss)]
    def product(z):
        a,x,v,m=parts(z,3)
        return a,np.einsum('nijc,nkjc,nklc->nilc',x,m,v)
    a,r=product(first);beta=float(((first[:,3:,3:]-a)*r).sum()/(r*r).sum())
    maps=dict(formProduct=ls(form),formFlexible=ls(full),linear=ridge(lam,False))
    report=dict(ridge=lam,loss=loss,beta=beta,protocol=sha(D/'robust.md'))
    for stage in ['second','third']:
        if stage=='second':
            from p4592_completion import anchor_mat
            z,x=anchor_mat('anchor1');other,_=anchor_mat('rest1');z[:,2:,2:]=other[:,2:,2:]
        else:
            z,x=third_mat('third1');other,_=third_mat('last1')
        y=other[48:,3:,3:]
        z=z[48:];z[:,3:,3:]=np.nan
        method={k:(flat(z,seen)@m).transpose(0,2,1).reshape(48,3,3,11)+z[:,:1,:1] for k,m in maps.items()}
        a,r=product(z);method['constant']=a+beta*r
        method['low']=estimate(z,3,.1,2)
        if stage=='third':need(np.allclose(method['low'],np.load(D/'thirdPred.npz')['low'][48:]),'same')
        need(all(np.isfinite(v).all()for v in method.values()),'finite')
        stats={};wt=weights9(np.arange(24))
        for task,fn in [('total',lambda x:x),('inter',dc)]:
            losses={k:(fn(v-y)**2).reshape(24,-1).mean(1)for k,v in method.items()}
            stats[task]={k:[float(e.mean()),ci(1-(wt@losses['low'])/(wt@e)),int((y.argmax(-1)==method[k].argmax(-1)).sum())]for k,e in losses.items()}
        report[stage]=stats
    print(report);save(D/'robust.json',report)
if __name__=='__main__':predictor()

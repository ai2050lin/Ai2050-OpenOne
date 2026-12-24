"""Local recomputation of refined cut and branch rescue, including ordering."""
from p4596_rescue import *
def confirm():
    g=get96()
    dr,dt,rr,n,dd,ct,z,p,y=g
    path1=valid96('refine1');path2=valid96('rescue1')
    fine=np.load(path1/'refine.npz')
    res=np.load(path2/'rescue.npz')
    chk=res['checks']
    need(abs(chk[0]-z['y40'][:24]).max()<.0005 and abs(chk[1]-z['cut40'][-1,:24]).max()<.0005,'rescue')
    need(abs(fine['scores'][0]-z['cut40'][3]).max()<.0005 and fine['ranks'][1:].tolist()==choose(),'refined')
    f=np.array([rr[n+a['a']]['family'] for a in ct[:330]])
    w=Family(f)
    baseline=y[:330]
    actual=z['y40'][:330].argmax(-1)
    cases=[];rall={};cmp={}
    low=jsonread(D/'result.json')['intervention']['main']
    for name,keys,arr in [('refined',list(map(str,fine['ranks'])),fine['scores']),('rescue',arms96,res['scores'])]:
        t0=jsonread(D/(name+'.json'))
        for key,X in zip(keys,arr):
            need(np.isfinite(X).all(),'nonfinite')
            # Recompute from individual per-coordinate deviations and mean subtraction.
            raw0=X.astype(float)
            raw0-=raw0.mean(-1,keepdims=True)
            found=np.einsum('kt,ntd->nkd',np.array([[1,1,1,1],[1,-1,1,-1]])/4,raw0)
            match=(X.argmax(-1)==actual).mean(1)
            a=t0[key]
            need(abs(a['top']['ci'][0]-w.avg(match))<1.e-9,'top')
            for j,k in enumerate('CM'):
                err=w.avg(mse(found[:,j]-baseline[:,j]))
                ref=w.avg(mse(p['mean'][:330,j]-baseline[:,j]))
                need(abs(a[k]['ci'][0]-(1-err/ref))<1.e-9,'loss')
            if name=='refined':low[key]=a
            rall[key]=[HUES[int(k)]for k in X[5].argmax(-1)]
    for k,b0 in [('name','question'),('questionTail','questionPrefix')]:
        u,r=[res['scores'][arms96.index(v)]for v in [k,b0]]
        cmp[k+'Vs'+b0]=dict(topDifference=w.ci((u.argmax(-1)==actual).mean(1)-(r.argmax(-1)==actual).mean(1)))
        for j,m in enumerate('CM'):
            cmp[k+'Vs'+b0][m]=w.compare(mse(labels(u)[:,j]-baseline[:,j]),mse(labels(r)[:,j]-baseline[:,j]))['gain']
    grid=sorted(int(k) for k in low if k.isdigit())
    info=dict(case5=rall,contrasts=cmp,lowerRefined={k:next((rank for rank in grid if all(low[str(v)][k]for v in grid if v>=rank)),5120) for k in ('pass','simul')},rankGrid=grid,
        check2048=float(fine['replay']),rescueCheck=float(res['err']))
    print(info)
    if (D/'confirm.json').exists():need(jsonread(D/'confirm.json')==info,'repeat')
    else:save(D/'confirm.json',info)
if __name__=='__main__':confirm()

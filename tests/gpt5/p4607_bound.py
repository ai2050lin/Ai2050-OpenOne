"""Post hoc primal/dual check. Original B19 tangent plane only, no linear-to-finite extrapolation claim."""
from p4607_solver import *
def active7(Q,b):
    n=len(b);J=[];w=np.zeros(n)
    for it in range(4000):
        gap=b-Q@w
        if gap.max()<1e-9:break
        a=int(gap.argmax())
        assert a not in J
        J.append(a)
        while J:
            u=np.linalg.solve(Q[np.ix_(J,J)],b[J])
            if min(u)>0:
                w[J]=u;break
            p=w[J]
            neg=np.flatnonzero(u<=0);idx=neg[np.argmin(p[neg]/np.maximum(p[neg]-u[neg],1e-30))]
            rho=p[idx]/max(p[idx]-u[idx],1e-30)
            w[J]+=rho*(u-p)
            w[J[idx]]=0;J.pop(idx)
    high=float(np.sqrt(w@Q@w));low=float(np.sqrt(max(0,2*w@b-high**2)))
    assert np.isfinite(low)and min(w)>=0 and gap.max()<1e-8 and high-low<1e-6
    return [low,high,int(len(J)),float(gap.max())]
def costs(tag):
    d=ok7(tag);p=jsonread(d.parent/'offline_plan.json')['design']
    sd=V7/p['seed']/'local';check(sd/'index.json',p['source'])
    H=np.load(sd/'H.npy');y=np.load(sd/'s.npy').astype(float);z=design6()[1]
    old=old7();trace=np.load(d/'trace.npz');stats=jsonread(d/'stats.json')
    out={};drift={}
    for k in ARMS:
        for j in range(2):
            sub=take7(j)
            key=k+str(j)
            for it in range(2):
                l=key+str(it);ms=mask7(k,it);v=z[sub[:32]]
                def val(s):
                    x=s[:32].astype(float);r=x[np.arange(32),v];x[np.arange(32),v]=-np.inf
                    return np.c_[r-np.logaddexp.reduce(x,1),r-x.max(1)]
                a=val(trace[l+'_start']);b0=val(trace[l+'_end'])
                drift[l]=[stats[l]['predictedGain'],*a[ms].mean(0).tolist(),*(b0-a)[ms].mean(0).tolist(),*(b0-a)[~ms].mean(0).tolist()]
            if k.startswith('d'):continue
            wait=sub[:32][~mask7(k,0)];teach=sub[:32][mask7(k,0)]
            use=np.r_[teach,sub[32:]]
            W=axes7(np.r_[z[teach],old[sub[32:]]])
            B=block_diag([*W,*fc(y[wait],z[wait])[:,None,:]],format='csr')
            idx=indices7(np.r_[use,wait]);A=B@(B@H[np.ix_(idx,idx)]).T
            C,scale=norm7(A);C=(C+C.T)/2
            Q=C[:-16,:-16]-C[:-16,-16:]@np.linalg.solve(C[-16:,-16:],C[-16:,:-16])
            Q=(Q+Q.T)/2;np.linalg.cholesky(Q)
            margins=np.einsum('ijk,ik->ij',W,y[use,:10]-y[use,10:])
            b=np.maximum(.1,.8*margins);b[:16]=.1
            rhs=(b-margins).ravel()/scale[:-16]
            out[key]=dict(unprotected=active7(Q[:160,:160],rhs[:160]),protected=active7(Q,rhs))
            print(key,np.round([u[1]for u in out[key].values()],4))
    save(V7/(tag+'_bound.json'),dict(costs=out,drift=drift))
if __name__=='__main__':costs(sys.argv[1])

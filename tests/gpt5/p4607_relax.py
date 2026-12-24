from p4607_bound import *
def minimum(tag,threshold,cap):
    d=ok7(tag);p=jsonread(d.parent/'offline_plan.json')['design']
    sd=V7/p['seed']/'local';check(sd/'index.json',p['source'])
    H=np.load(sd/'H.npy');y=np.load(sd/'s.npy').astype(float);z=design6()[1]
    old=old7();trace=np.load(d/'trace.npz');stats=jsonread(d/'stats.json')
    out={};drift={}
    for k in ARMS[:4]:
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
            b=np.full_like(margins,threshold);b[:16]=cap
            rhs=(b-margins).ravel()/scale[:-16]
            out[key]=dict(unprotected=active7(Q[:160,:160],rhs[:160]),protected=active7(Q,rhs))
            print(key,np.round([u[1]for u in out[key].values()],4))
    return out

if __name__=='__main__':
    tag=sys.argv[1]
    vals={str(i):minimum(tag,i,i) for i in [0.,.1]}
    save(V7/(tag+'_thresholds.json'),vals)

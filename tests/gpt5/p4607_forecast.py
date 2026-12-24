"""Recompute the two precommitted trial forecasts against each step, preserving the 10 rivals."""
from p4607_train import *
def summary7(tag):
    d=ok7(tag);p=jsonread(d.parent/'offline_plan.json')['design']
    tr=np.load(d/'trace.npz');stats=jsonread(d/'stats.json');z=design6()[1];h=old7()
    data={};geo={};res={};runs={}
    for it in range(2):
        path=d/f'forecast{it}.npz';seal=jsonread(d/f'seal{it}.json');check(path,seal['file'])
        f=np.load(path)
        need((d/f'seal{it}.json').stat().st_mtime<=(d/'trace.npz').stat().st_mtime,'pre')
        for k,j,name in jobs7():
            key=name+str(it);sub=take7(j);a=np.r_[z[sub[:32]],h[sub[32:]]]
            x=delta7(tr[key+'_start']);y=delta7(tr[key+'_end'])
            small=delta7(tr[key+'_probe'])-x;lin=tr[key+'_linear']
            pred=f[key]
            assert np.allclose(pred,np.stack([x,x+lin,x+small/.4,x+lin+(small-.4*lin)/.16]),rtol=0,atol=1e-10)
            axes=axes7(a)
            def margins(v):return np.einsum('ijk,...ik->...ij',axes,v)
            real=margins(y);fore=margins(pred)
            data[key]=(real,fore,margins(x),mask7(k,it))
            C=tr[key+'_C'];sd=tr[key+'_sd'];z0=z[sub[:32]]
            same=z0[:,None]==z0;within=mask7(k,0);mb=within[:,None]!=within
            g=C[:32,:32];near=C[np.arange(32),np.arange(32)+32]
            def mean(mask):return float(g[mask].mean())
            geo[key]=dict(near=float(near.mean()),within=mean(same&~np.eye(32,dtype=bool)),across=mean(~same),
              crossSame=mean(same&mb),crossDiff=mean((~same)&mb),rank=float(np.trace(g)**2/(g*g).sum()),
              meanNorm=float(sd[:32].mean()),perPair=near.tolist(),teacherHits=int((real[:32].min(1)>0).sum()),
              protectionBad=int((real[32:].min(1)<0).sum()))
    def metric(rows):
        y=np.stack([r[0]for r in rows]);a=np.stack([r[1]for r in rows],axis=1);x=np.stack([r[2]for r in rows])
        flips=y.min(-1)<0;weak=y.min(-1).argsort(1);d0=y-x
        out=dict(n=int(flips.size),miss=int(flips.sum()),methods={})
        for method,q in zip(seal['method'],a):
            e=q-y;u=q.min(-1)<0;r=q.min(-1).argsort(1)
            cnt=int((flips&u).sum())
            out['methods'][method]=dict(rms=float((e**2).mean()**.5),
               nearestRMS=float(np.mean((q.min(-1)-y.min(-1))**2)**.5),
               tp=cnt,fp=int((u&~flips).sum()),fn=int((~u&flips).sum()),
               worst=int((r[:,0]==weak[:,0]).sum()),overlap10=float(np.mean([len(set(v[:10])&set(w[:10]))for v,w in zip(r,weak)])))
        return out
    for name,ks in [('all',ARMS[:4]),('two',ARMS[4:]),('sameSplit',ARMS[:2])]+[(k,[k])for k in ARMS]:
        for label,its in [('both',[0,1]),('first',[0]),('second',[1])]:
            rows=[data[k+str(j)+str(i)] for k in ks for j in range(2)for i in its]
            o={}
            for var in ('teach','active','protect'):
                def pick(r):
                    idx={'teach':np.arange(32),'active':np.flatnonzero(r[3]),'protect':np.arange(32,160)}[var]
                    return r[0][idx],r[1][:,idx],r[2][idx]
                o[var]=metric([pick(r)for r in rows])
            res[name+'_'+label]=o
    for k in ARMS:
        a=[geo[k+str(j)+'1']['teacherHits']for j in (0,1)]
        runs[k]=a
        print(k,a)
    for key in ['all_both','all_first','all_second','two_both']:
        print(key,[(role,np.round([r['rms']for r in v['methods'].values()],4).tolist())for role,v in res[key].items()])
    save(V7/(tag+'_gradient.json'),geo);save(V7/(tag+'_prediction.json'),res)
if __name__=='__main__':summary7(sys.argv[1])

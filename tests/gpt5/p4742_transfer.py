"""Post hoc transfer checks. No threshold selection or further model intervention."""
from p4742_score import *
def transfers():
    ok={};free={};sets={};A={}
    for tag in MODELS:
        doc=read(R/f'{tag}.json');rows=doc['rows']
        a=np.load(R/tag/'scores.npz');raw=a['logits'].astype(float)
        A[tag]=dict(zip(read(R/tag/'arms.json'),center(raw)))
        y=np.array([r['gold']for r in rows])
        ok[tag]=(win(raw[0])==y).reshape(-1,8).all(1)
        free[tag]=(a['tokens'][0,:,0]==np.array(doc['cols'])[:11,0][y]).reshape(-1,8).all(1)
        def words(r):return set(r['ids'][i] for i in r['N'])
        sets[tag]=np.array([words(r).isdisjoint(words(rows[i^2])|words(rows[i^6]))for i,r in enumerate(rows)]).reshape(-1,8).all(1)
    common=np.logical_and.reduce(list(ok.values()));cFree=np.logical_and.reduce(list(free.values()))
    clean=np.logical_and.reduce(list(sets.values()))
    same=np.array([r['family']==rows[i^4]['family']and not any(c in r['name'].lower()for c in vocab[:11])for i,r in enumerate(rows)]).reshape(-1,8).all(1)
    plant=np.arange(392)>=192
    groups={'daily':~plant,'plant':plant,'dailyOK':common&~plant,'plantOK':common&plant,
              'dailyOKclean':~plant&common&clean&same,'plantOKclean':plant&common&clean&same,'freeOK':cFree}
    out={}
    for tag,L in A.items():
        out[tag]={}
        for group,k in {**groups,'ownOKdaily':~plant&ok[tag],'ownOKplant':plant&ok[tag]}.items():
            if not k.any():out[tag][group]={'pairs':0};continue
            m=k.repeat(8);x=L['nat'][m];base=L['dropLate'][m]
            a=x-base;b=L['alias'][m]-base
            den=sq(a).sum();alignment=dot(a,b).sum()/den;cost=sq(b).sum()/den
            om=np.arange(11)[None]!=y[m,None]
            drop=lambda x:center(x[om].reshape(-1,10))
            u,v=drop(a),drop(b)
            score=1-sq(a-b).sum()/den
            assert abs(score-(2*alignment-cost))<1e-8
            gain=mse(a)-mse(a-b)
            pair=gain.reshape(-1,8).mean(1)
            rng=np.random.default_rng(4742)
            ci=np.quantile(pair[rng.integers(len(pair),size=(4000,len(pair)))].mean(1),[.025,.975])
            out[tag][group]=dict(pairs=int(k.sum()),alignment=alignment,cost=cost,skill=score,
                noGold=1-sq(u-v).sum()/sq(u).sum(),winBefore=int((win(base)==win(x)).sum()),
                winAfter=int((win(base+b)==win(x)).sum()),corrected=int(((win(base)!=win(x))&(win(base+b)==win(x))).sum()),
                harmed=int(((win(base)==win(x))&(win(base+b)!=win(x))).sum()),
                pairImproved=int((pair>0).sum()),gain=pair.mean(),lo=ci[0],hi=ci[1])
    write(R/'transfer.json',out)
    write(R/'common.json',{name:np.where(k)[0].tolist()for name,k in groups.items()})
if __name__=='__main__':transfers()

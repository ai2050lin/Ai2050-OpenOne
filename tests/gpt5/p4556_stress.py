"""Drop affected pairs and quantify nonadditivity using vector rather than loss-scale interactions."""
from p4556_call import *
def run(d,store):
    doc=data();sub=doc['subjects'];pairs=doc['pairs'];idx=np.asarray([p['ids']for p in pairs])
    trace=[];clean=[]
    for mode in ['bridge','focus']:
        z=field(mode)['score'];scores=z[...,:11].astype(float)
        bad=(z[...,0,:]!=z[...,1,:]).any(-1);skip=bad[idx].any((1,2,3))
        print(mode,'rows affected',bad.sum(),'pairs removed',skip.sum())
        for j in np.argwhere(bad):
            v=z[tuple(j)]
            trace.append(dict(mode=mode,code=sub[j[0]]['code'],frame=j[1],form=j[2],maxScore=float(abs(v[0,:11]-v[1,:11]).max()),top=classify(v[:2,:11]).tolist()))
        u=center(scores)
        x=u[idx[:,0]]-u[idx[:,1]]
        put=lambda i:x[...,i,:]
        err=sq(x-x[...,8:9,:])
        # Write-level factorial change measured at the final scores, averaged over both pair orders.
        mix=put(2)+put(3)-put(1)
        win=put(5)+put(6)-put(0)
        for tag,flags in [('all',np.ones(len(skip),bool)),('clean',~skip)]:
            keep=np.flatnonzero(flags)
            for g,b0,agg in sets([pairs[j]for j in keep]):
                i=keep[b0]
                for r,sl in [('both',slice(0,2)),('common',slice(0,1)),('science',slice(1,2))]:
                    def avg(y):return y[i,:,sl].mean((1,2))
                    def E(k):return avg(err[...,k])
                    den=E(0);full=avg(sq(put(4)-put(1)))
                    labels=dict(**g,mode=mode,set=tag,form=r)
                    measures={name: (den-E(k),den)for k,name in enumerate(PATHS[1:],1)}
                    measures.update(vMinusA=(E(2)-E(3),den),overBestV=(E(3)-E(4),den),overBestA=(E(2)-E(4),den),
                        additiveG=(den-avg(sq(mix-put(8))),den),interaction=(avg(sq(mix-put(4))),full),
                        additiveTime=(den-avg(sq(win-put(8))),den),overlapTime=(avg(sq(win-put(4))),full),
                        sham=(avg(sq(put(0)-put(1))),den))
                    clean.append(add(labels,agg,dict(vWins=avg(score49(err[...,2]-err[...,3]))),measures))
    check41(d,'sensitivity.csv',clean,store);check41(d,'self.csv',trace,store)
if __name__=='__main__':
    spec=dict(SPEC,design="Post hoc remove every pair involving any recipient with a single changed self-write score or top token. Nonadditivity = ||Xboth-XA-XV+Xown||² / ||Xboth-Xown||² in centered A-B outcome, not a percentage of mechanistic synergy. Check simple additive output surrogate against donor, compare joint and individual. Same for adding two separate time interventions; unmodified arm baseline for time. BF16 precision and downstream nonlinear effects remain.")
    calc(protocol('stress',spec,['internal','identification','routes','call','stress'],['transfer','focus','bridge']),run)

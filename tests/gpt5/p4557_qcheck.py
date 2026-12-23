"""P4557. Frame-dependent name routing, score-space matching and raw dose."""
from p4557_focus import *
def run(d,store):
    mat=doc();sub=mat['subjects'];pairs=mat['pairs'];ij=np.array([v['ids'] for v in pairs]);a,b=ij.T
    v=field('qdose');ref=p56.field('focus')['score'];raw=v['score']
    require(np.array_equal(raw[...,:2,:],ref[...,[0,2],:]),'P4556 replay')
    x=center(raw[...,:11].astype(float));shift=x[a]-x[b]
    clean=(ref[ij,...,0,:]==ref[ij,...,1,:]).all((1,2,3,4))
    top=classify(x);truth=np.array([s['gold'] for s in sub])[:,None,None]
    dose,matched,quant,pre=[v[k].astype(float).sum(0).reshape(len(sub),2,2,len(ARM))for k in ['dose','matched','quant','unc']]
    cuts=[];totals=[];cases=[]
    for estimand,vec in [('contrast',shift),('common',(x[a]+x[b])/2)]:
        err=sq(vec-vec[:,:,:,1:2]);total=sq(vec-vec[:,::-1,:,0:1])
        for kind,ok in [('all',np.ones(len(pairs),bool)),('clean',clean)]:
            ids=np.flatnonzero(ok)
            for g,ix,agg in sets([pairs[j]for j in ids]):
                i=ids[ix]
                for tag,sl in [('both',slice(None)),('common',slice(0,1)),('scientific',slice(1,2))]:
                    E=err[i,:,sl].mean((1,2)).T;T=total[i,:,sl].mean((1,2)).T
                    for j,key in enumerate(ARM):
                        meta=dict(**g,metric=estimand,rows=kind,form=tag,arm=key)
                        cuts.append(add(meta,agg,dict(E=E[j],T=T[j]),dict(
                            Aonly=(E[0]-E[j],E[0]),full=(T[0]-T[j],T[0]),Aqk=(E[3]-E[2],E[0]),
                            Amc=(E[7]-E[6],E[0]),Ank=(E[5]-E[4],E[0]),Fqk=(T[3]-T[2],T[0]),Fmc=(T[7]-T[6],T[0]))))
    for g,i,agg in sets(sub):
        for j,key in enumerate(ARM):
            totals.append(add(dict(**g,arm=key,nPrompt=int(top[i,...,j].size),
                correct=int((top[i,...,j]==truth[i]).sum()),flip=int((top[i,...,j]!=top[i,...,0]).sum())),
                agg,dict(dose=dose[i,...,j].mean((1,2)),matched=matched[i,...,j].mean((1,2)),quant=quant[i,...,j].mean((1,2)),pre=pre[i,...,j].mean((1,2))),{}))
    for i,s in enumerate(sub):
        if s['code']not in ['CAVE8','LIPR','SIDI2','SACA8','TRCE9']:continue
        for j,key in enumerate(ARM):
            y=shift[(ij==i).any(1)]
            def G(r):return 1-sq(y[:,:,:,j]-r).sum()/sq(y[:,:,:,0]-r).sum()
            cases.append(dict(code=s['code'],arm=key,top=top[i,...,j].tolist(),gold=s['gold'],
                Aonly=G(y[:,:,:,1]),full=G(y[:,::-1,:,0]),dose=dose[i,...,j].mean()))
    for tag,rows in [('contrast',cuts),('behavior',totals),('cases',cases)]:check41(d,tag+'.csv',rows,store)
    pack(d,'summary.npz',dict(top=top,clean=clean,dose=dose,matched=matched,quant=quant,pre=pre),store)
if __name__=='__main__':
    spec=dict(SPEC,method="G=one minus ratio of equal-genus mean squared centered 11-hue errors. Aonly target A vs F, full target other prefix's natural output vs F. Pair differences primary, half sum common component secondary. Keep directions separate before squaring. Aqk=Q minus K, Amc=mass minus conditional, Ank=nameK minus otherK. Sensitivity discard whole pairs with any P4556 sham difference in 15 scores. Check dose and hue behavior separately. Dose paired within arm groups as qdose, after O intended per query. Unmatched full trajectories. Require both A and full for Q-vs-K preference.")
    calc(protocol('qcheck',spec,['qcheck','focus','qdose'],['focus','qdose']),run)

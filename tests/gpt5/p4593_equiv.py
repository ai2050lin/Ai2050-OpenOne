from p4593_score import *
def equiv(d,p):
    y=cent(np.load(d/'scores.npz')['y'].astype(float).reshape(360,6,6,11))
    report={}
    for i,(u,v) in enumerate(swaps[:2]):
        z=y[:,u][:,:,v];h=z[:,3:,3:].copy();z[:,3:,3:]=np.nan
        w=p['W'];lin=linear(z,w);lo=estimate(z,3,.1,2)
        a0=np.zeros_like(lin);err=[];lowmax=0.;drift=[]
        for a,b0 in itertools.product(itertools.permutations(range(3)),repeat=2):
            z1=z[:,[0,1,2,*[3+j for j in a]]][:,:,[0,1,2,*[3+j for j in b0]]]
            undo=lambda t:t[:,np.argsort(a)][:,:,np.argsort(b0)]
            s=undo(linear(z1,w));t=undo(estimate(z1,3,.1,2))
            lowmax=max(lowmax,float(abs(t-lo).max()))
            a0+=s/36;err.append(float(((s-h)**2).mean()))
            drift.append(float(((s-lin)**2).mean()))
        need(abs(dc(a0)).max()<1.e-9 and lowmax<1.e-9,'permutation')
        models={'W':lin,'rank2':lo,'symW':a0,'mixed':a0+dc(lo)}
        scores={}
        for k,r in models.items():
            e=r-h
            scores[k]=dict(total=float((e*e).mean()),inter=float((dc(e)**2).mean()),correct=int((h.argmax(-1)==r.argmax(-1)).sum()),
              vsLow=ci(1-WTS@loss(e)/(WTS@loss(lo-h))))
        report[str(i)]=dict(symMax=float(abs(dc(a0)).max()),lowMax=lowmax,mean=float(np.mean(err)),min=float(min(err)),max=float(max(err)),meanDrift=float(np.mean(drift)),models=scores)
    print(report);save(D/'equiv.json',report)
if __name__=='__main__':equiv(*start('test1'))

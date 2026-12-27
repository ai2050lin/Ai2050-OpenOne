"""Secondary assessment of what an unselected donor transfers. Observed endpoints for diagnosis only."""
from p4692_score import *
from p4691_predict import unit
def diagnostic(tag):
    d=verify(tag[0])
    z=np.load(d/'arms.npz')
    p=np.load(d/'forecast.npz')
    rows=read(B/f'{tag}_new.json')
    n=len(rows)
    cycle=np.array([v['cycle']for v in rows])
    mask=np.arange(n)!=cycle
    recipient=center(z['base'][:n])
    donor=recipient[cycle]
    swap=center(z['cycle_full'])
    x=recipient.argmax(1)
    y=donor.argmax(1)
    observed=swap.argmax(1)
    def count(sel):
        return dict(n=int(sel.sum()),toDonor=int(((observed==y)&sel).sum()),kept=int(((observed==x)&sel).sum()),
             neither=int(((observed!=x)&(observed!=y)&sel).sum()))
    result=dict(equal=count(mask&(x==y)),unequal=count(mask&(x!=y)),all=count(mask))
    real=donor-recipient
    diff=swap-recipient
    def mag(v):return np.abs(pairs(v)).mean(1)
    def summary(v):
        return ci(v[mask],np.arange(n)[mask]//2)
    result['donorResidual']=summary(mag(swap-donor))
    result['movement']=summary(mag(diff))
    result['cos']=summary((unit(real)*unit(diff)).sum(1))
    # Also compare using the model-independent donor index to redirect sealed predictions.
    for key in ['direct','joint']:
        pred=p[key]
        result[key]=dict(donorOnly=summary(mag(pred[cycle]-swap)),change=summary(mag(pred[cycle]-pred-diff)),
            flip=flips(recipient[mask],swap[mask],pred[mask],pred[cycle][mask]))
    clean=np.ones(n,dtype=bool)
    for m in models:
        train=read(B/f'{m}_known.json')
        pieces={i for r in train for i in r['ids'][r['lo']:r['hi']]}
        panel=read(B/f'{m}_new.json')
        clean&=np.array([pieces.isdisjoint(r['ids'][r['lo']:r['hi']])for r in panel])
    result['disjoint']=dict(n=int(clean.sum()//2),direct=float(mag(p['direct']-recipient)[clean].mean()),
        joint=float(mag(p['joint']-recipient)[clean].mean()),transfer=count(mask&clean&clean[cycle]&(x!=y)))
    result['matches']=np.stack([x,y,observed],1).tolist()
    write(B/f'{tag}_diagnostic.json',result)
    for key in ['equal','unequal','donorResidual','movement','cos','disjoint','direct']:
        print(tag,key,result[key])
if __name__=='__main__':diagnostic(sys.argv[1])

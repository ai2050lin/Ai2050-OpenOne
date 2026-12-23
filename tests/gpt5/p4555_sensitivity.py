"""Post hoc audit. Equal dose subsets and exclusion of self-write roundoff. No retuning."""
from p4555_base import *
def run(d,store):
    f=field('heads');scores=f['score'];raw=scores[...,:11].astype(float)
    dev=scores[...,0,:]-scores[...,7,:]
    drift=(dev!=0).any(-1);exclude=drift.any((1,2,3,4))
    v=panel();j,n,_=v['idx'];items=v['recs'][j:j+n]
    print('sham rows',int(drift.sum()),'indices',np.flatnonzero(exclude),'max',float(abs(dev).max()),
        'top changes',int((classify(raw[...,0,:])!=classify(raw[...,7,:])).sum()))
    vals=center(raw[:n]);deltas=(vals[:,:,:,:,0]-vals[:,:,:,:,1]).mean(2)
    err=sq(deltas-deltas[:,:,:,:1]);truth=sq(deltas[...,0,:])
    dose=f['dose'].astype(float).sum(0).reshape(-1,2,2,2,2,8)[:n].mean((2,4))
    ratio=dose[...,2]/dose[...,5]
    ordinary=np.ones((n,2,2),bool);ok=(~exclude[:n])[:,None,None]&ordinary
    agree=ok&(ratio>=.8)&(ratio<=1.25)
    rows=[]
    for rule,base in [('all',ordinary),('clean',ok),('balanced',agree)]:
        for rec in ['both','common','scientific']:
            mask=base.copy()
            if rec!='both':mask[:,:,int(rec=='common')]=False
            keep=mask.any((1,2));used=[x for i,x in enumerate(items)if keep[i]]
            if not len(used):continue
            def val(y):return (mask*y).sum((1,2))[keep]/mask.sum((1,2))[keep]
            g=group49(used)if meta49(used)['families']>=4 else None
            a,b=val(err[...,1]),val(err[...,4]);scale=val(truth);p,q=val(dose[...,2]),val(dose[...,5])
            win=val(score49(err[...,3]-err[...,2]));control=val(score49(err[...,6]-err[...,5]))
            rows.append(add(dict(rule=rule,receiver=rec,cells=int(mask.sum()),**meta49(used)),g,
                dict(W=win,controlW=control,adv=win-control,larger=val(score49(err[...,1]-err[...,4]))),
                dict(H=(a,scale),J=(b,scale),excess=(a-b,scale),nominal=(p,q),sham=(val(err[...,7]),scale))))
    check41(d,'strata.csv',rows,store)
    pack(d,'comparison.npz',dict(exclude=exclude,dev=dev,doseRatio=ratio,stable=agree,loss=err),store)
if __name__=='__main__':
    spec=dict(SPEC,extra="Post hoc after 17 nonidentical sham entries over two prompts. Remove whole pair on any self-write change; additionally within each pair and cell require candidate/control planned squared contrast ratio in [0.8,1.25] (summed over layers and averaged over orders and owners), then average cells within each eligible pair. H and J cut losses scaled by natural contrast energy. Doses are targets, not actual downstream trajectory norms. Selection is not randomized, no confirmation.")
    calc(protocol('sensitivity',spec,['sensitivity'],['heads','headtest']),run)

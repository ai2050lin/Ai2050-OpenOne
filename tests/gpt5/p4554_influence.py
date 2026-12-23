"""Posthoc paired robustness. Remove whole families, repeated pairs, and the shared code, no tuning."""
from p4554_base import *
from p4554_repair import ARMS
def run(d,store):
    sel,items,_=cases54();z=load54('repair')
    n=len(sel)
    tags=['F','cut','near','nonlinear']
    y=z['score'][...,:11].astype(float).reshape(n,2,2,2,len(ARMS),11)[...,[ARMS.index(k)for k in tags],:]
    gold=np.array([v['gold'] for v in items]);ok=classify(y)==gold[:,None,None,:,None]
    e=deltas(y);loss=sq(e-e[:,:,:1])
    family=np.array([v['family'] for v in items]);g=np.array([v['genus'] for v in items])
    sets=dict(all=np.ones(n,bool),no200204=~np.isin(sel,[200,204]),noMURI2=np.array(['MURI2'not in v['code']for v in items]))
    sets.update({'except_'+x:family!=x for x in sorted(set(family))})
    rows=[];small=[]
    for scope,m in sets.items():
        ex=[items[i]for i in np.flatnonzero(m)];agg=group49(ex)
        for r in range(2):
            d0,d1,d2=loss[m,r,1:].T
            arms=ok[m,r]
            damaged=arms[:,:,:,0]&~arms[:,:,:,1]
            row=dict(scope=scope,**meta49(ex),reg=r,harmedPairs=int(damaged.any((1,2)).sum()),median=float(np.median(d1-d2)),
                harmed=int(damaged.sum()),both=int((damaged&arms[:,:,:,2]&arms[:,:,:,3]).sum()),
                nearOnly=int((damaged&arms[:,:,:,2]&~arms[:,:,:,3]).sum()),fullOnly=int((damaged&~arms[:,:,:,2]&arms[:,:,:,3]).sum()))
            rows.append(add(row,agg,dict(fraction=score49(d1-d2)),dict(gap=(d1-d2,d0),full=(d0-d2,d0),near=(d0-d1,d0))))
    for r in range(2):
        diff=(loss[:,r,2]-loss[:,r,3])/np.array([sum(g==k)for k in g])
        for i in np.argsort(-diff):
            small.append(dict(reg=r,pair=sel[i],code=items[i]['code'],share=diff[i]/diff.sum(),lost=int((ok[i,r,:,:,0]&~ok[i,r,:,:,1]).sum())))
    for key,vals in [('delete',rows),('share',small)]:check41(d,key+'.csv',vals,store)
if __name__=='__main__':
    calc(protocol('influence',dict(SPEC,analysis="Posthoc after diagnostic that P4553 pairs 200/204 account for >50% of the numerator gap. No model changes. Leave out each family, both pairs or their shared species, recompute weights; raw paired rescues."),['repair','influence'],['repair','dose']),run)

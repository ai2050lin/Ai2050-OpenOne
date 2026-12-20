"""Fixed physical budgets on family-disjoint comparisons, plus per-case anatomy."""
import p4524_base
from p4530_account import *
def split30(rows):
    fam=sorted({v['family']for v in rows},key=lambda s:digest([4530,s]))
    return np.array([v['family']in fam[::2]for v in rows])
def units30(q,log):
    need(book(A30)['unitGate'],'rounding gate')
    X=panel28(M30);V=panel28(A30);gain=V['scales'];D=V['parts'];rows=readcsv16(M30)
    split=split30(rows);train=split&~X['near'];test=~split
    n=len(rows);pairs=[indices30(X,h)for h in (0,1)]
    f=[v['family']for k,v in enumerate(rows)if train[k]]
    weights=np.array([1/f.count(s) for s in f],float);weights/=weights.sum()
    panels=dict(train=split);tables=[];cases=[];summary={};errs=[]
    # Collapse residual coordinates within each actual attention head before comparing heads.
    for kind,(role,act,mat,budget,width) in enumerate([('head','head','O',2,40),('unit','z','D',128,17408)]):
        totals=[];static=[];activity=[];full=[]
        for h,l in enumerate(range(27,34)):
            data,P=blocks30(l);z=B17(data[act]).astype(float);W=P[mat].astype(float)
            aa=[]
            for it,(sel,p,t)in enumerate(pairs):
                dev=z[p]*gain[h,kind,p,None]-z[t]*gain[h,kind,t,None]
                product=(dev*W[sel]).reshape(n,width,-1).sum(2)
                errs.append(float(abs(product.sum(1)-D[it,h,kind,:,3]).max()))
                aa.append(product)
                if not it:activity.append(weights@(dev[train].reshape(len(f),width,-1)**2).sum(2))
            static.append(weights@(W[sel[train]].reshape(len(f),width,-1)**2).sum(2))
            totals.append(weights@(aa[0][train]**2));full.append(np.stack(aa))
            log(role+str(l),kind*7+h+1,15)
        allparts=np.concatenate(full,axis=2);del full
        watts=np.concatenate(totals);wstatic=np.concatenate(static);wa=np.concatenate(activity)
        truth=allparts.sum(-1)
        panels[role+'_total']=truth;panels[role+'_energy']=watts
        def top(a,k):return np.argsort(-a,kind='stable')[:k]
        opts=dict(development=top(watts,budget),weights=top(wstatic,budget),activity=top(wa,budget),
           random=np.random.default_rng(4530+kind).choice(len(watts),size=budget,replace=False))
        if kind==0:opts['oldHeads']=np.array([1*40+6,3*40+5])
        if kind==1:opts['perLayer']=np.concatenate([h*width+top(watts[h*width:(h+1)*width],19 if h<2 else 18)for h in range(7)])
        summary[role]=[list(map(int,divmod(int(j),width)))for j in opts['development'][:12]]
        for tag,ids in opts.items():
            pred=allparts[:,:,ids].sum(-1)
            panels[role+'_'+tag+'_ids']=ids
            panels[role+'_'+tag]=pred
            for pool,mask in masks30(X).items():
                for condition,sub in [('test',test),('discovery',split),('testDominated',test&X['dominated'])]:
                    t=mask&sub
                    w=weights29(rows,t)
                    for flip in (0,1):
                        y=truth[flip,t];z=pred[flip,t]
                        stats=dict(pool=pool,subset=condition,orderFlip=flip,role=role,method=tag,budget=len(ids),**report29(rows,t))
                        ci21(stats,'R',1-(w@((y-z)**2))/(w@(y**2)))
                        ci21(stats,'signed',w@z)
                        stats['target']=float(y.mean());stats['signHit']=int((y*z>0).sum())
                        tables.append(stats)
        for flip in (0,1):
            H=allparts[flip]
            # Magnitude oracle only, not a proposed cross-case choice.
            ids=np.argmax(abs(H),axis=1);choices=np.unique(ids,return_counts=True)
            summary[role+str(flip)+'Distinct']=len(choices[0])
            best=np.take_along_axis(H,np.argpartition(abs(H),-budget,axis=1)[:,-budget:],axis=1)
            for i,row in enumerate(rows):
                j=int(ids[i]);u,v=divmod(j,width)
                cases.append(dict(pool=row['pool'],code=row['code'],rival=row['rival'],role=role,orderFlip=flip,discovery=bool(split[i]),
                   topBlock=u+27,topUnit=v,contribution=H[i,j],full=truth[flip,i],selected=panels[role+'_development'][flip,i],
                   absFraction=float(abs(best[i]).sum()/max(abs(H[i]).sum(),1.e-15))))
        del allparts
    need(max(errs)<1.e-8,'native sums');archive20(U30,**panels);log('close',15,15)
    return dict(summary=summary,error=max(errs),trainN=len(f),trainFamilies=len(set(f)),
      limit='Development IDs in summary are [block minus 27,index]. Test families not used to rank units, but the pairs were selected by old scores. Same actual scaled activations and projected weights, retrospective reconstruction of direct writes only. No layer normalization term, residual rounding, or causality. Never sum conditional and all populations.'),cases,tables
if __name__=='__main__':
    stage30(U30,units30,'Post hoc physical sparsity. Discovery and test by alternating whole target families sorted by hash 4530. Rank 2 of 280 heads and 128 of 121856 SwiGLU products by target-family-balanced squared direct write difference, discovery full catalog all statuses. Retain previous B28 H6 B30 H5 and weight, activation, seeded random controls. Test full signed sum without refit or gain in disjoint target families and opposite-order comparison. Require R>.10 lower>0 and gain >.05 over strongest simple controls in both orders and both pools. Rival overlap and target selection prevent blind claims.',[M30,C30,A30],['p4530_account.py','p4530_native.py'])

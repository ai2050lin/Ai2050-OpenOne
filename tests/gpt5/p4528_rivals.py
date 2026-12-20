"""Displacement under nested flower-name catalogs. Competitors, score margins and exposure."""
import p4524_base
from p4528_base import *
from math import comb
def margins28(S,ii,extra):
    events=[]
    for o in (0,1):
        for d in (0,1):
            Y=S[o] if not d else S[o].T
            own=Y[ii,ii]
            old=Y[np.ix_(ii,ii)].copy()
            best=np.partition(old,-10,axis=1)[:,-10:];best.sort(1)
            gap=best[:,-1]-best[:,-2];scale=best[:,-1]-best[:,0]
            np.fill_diagonal(old,-np.inf)
            existing=ii[old.argmax(1)]
            ext=Y[np.ix_(ii,extra)]
            add=extra[ext.argmax(1)]
            events.append(dict(order=o,side=d,old=existing,add=add,margin=own-Y[ii,existing],new=own-Y[ii,add],
                violation=ext>=own[:,None]-1.e-7,gap=gap,rel=gap/np.where(scale>1e-12,scale,1),top=best[:,-1]))
    return events
def rivals28(q,log):
    C=panel28(F28)['centered'];S=C.sum(0);r=meta28()
    rows=[];summary=[];pan={};out={}
    for k,(tag,ii,extra)in enumerate(cohorts28()):
        E=margins28(S,ii,extra)
        old=np.stack([e['margin'] for e in E],1);new=np.stack([e['new'] for e in E],1)
        base=(old>1.e-7).all(1);lost=(new<=1.e-7).any(1)&base
        weak=new.argmin(1);hit=np.stack([e['violation'] for e in E],1)
        count=hit.any(1).sum(1)
        need(np.array_equal(count[base]>0,lost[base]),'displaced')
        if not k:need(base.sum()==74 and lost.sum()==20,'frozen targets')
        pan[tag+'_row']=ii;pan[tag+'_extra']=extra;pan[tag+'_base']=base;pan[tag+'_lost']=lost
        pan[tag+'_bad']=hit;pan[tag+'_worst']=weak
        for label in ['margin','new','old','add','gap','rel','top']:pan[tag+'_'+label]=np.stack([e[label]for e in E],1)
        def delta(i,j,e):
            o=e['order'];a,b=(i,j)if not e['side']else (j,i)
            return C[:,o,i,i]-C[:,o,a,b]
        for local in np.flatnonzero(base):
            i=ii[local];v=r[i]
            for l,e in enumerate(E):
                h=e['old'][local];j=e['add'][local]
                targets=set(extra[e['violation'][local]].tolist());targets.add(int(j))
                for other in sorted(targets):
                    u=r[other];o=e['order'];side=e['side']
                    parts=delta(i,other,e);before=delta(i,h,e)
                    rows.append(dict(panel=tag,code=v['code'],taxon=v['taxon'],alias=v['alias'],family=v['family'],lost=bool(lost[local]),
                         primary=bool(l==weak[local]and other==j),query=label28(v,side),answer=label28(v,1-side),qOrder=['NP','PN'][o^side],
                         direction=['science','alternate'][side],source=u['source'],priorRival=label28(r[h],1-side),competitor=label28(u,1-side),
                         rivalCode=u['code'],rivalTaxon=u['taxon'],sameFamily=u['family']==v['family'],sameGenus=(v['family'],v['genus'])==(u['family'],u['genus']),
                         sameColor=v['color']==u['color'],oldMargin=before.sum(),newMargin=parts.sum(),alarm=other in extra[e['violation'][local]],
                         hardest=other==j,distinctThreats=int(count[local]),**{s:t for s,t in zip(LABEL28,parts)},hidden=parts[1:].sum()))
        # Survival under exact sampling without replacement from this fixed added catalog.
        for n in sorted(set([0,1,10,50,100,200,400,600,len(extra)])):
            den=comb(len(extra),n)
            prob=np.array([comb(len(extra)-int(x),n)/den for x in count[base]])
            summary.append(dict(panel=tag,initial=len(ii),eligible=int(base.sum()),pool=len(extra),added=n,
                expected=float(prob.sum()),expectedFraction=float(prob.mean())))
        top=[v for v in rows if v['panel']==tag and v['primary']]
        out[tag]=dict(eligible=int(base.sum()),lost=int(lost.sum()),kept=int((base&~lost).sum()),
          primaryLost=dict(Counter(v['direction']for v in top if v['lost'])),primarySource=dict(Counter(v['source']for v in top if v['lost'])),
          distinctChallengers=int(count[base].sum()),once=int((count[base]==1).sum()),max=int(count[base].max()),
          byGroup={})
        for label,a in [('lost',True),('kept',False)]:
            Z=[v for v in top if v['lost']==a]
            out[tag]['byGroup'][label]=dict(n=len(Z),families=len({x['family']for x in Z}),sameFamily=sum(x['sameFamily']for x in Z),
              sameColor=sum(x['sameColor']for x in Z),sameGenus=sum(x['sameGenus']for x in Z),oldMedian=float(np.median(old[lost if a else base&~lost].min(1))),
              scoreParts=dict(Counter(('L+'if v['spelling']>0 else 'L-')+('H+'if v['hidden']>0 else 'H-')for v in Z)))
        log(tag,k+1,2)
    archive20(D28,**pan)
    return dict(out=out,limit='Primary row = most adverse of the four true-minus-best-added margins. All beats and margin ties included. No additional data sampled. Survival exact only for uniform subsets of the finite roster, not extrapolatable.'),rows,summary
if __name__=='__main__':
    stage28(D28,rivals28,'Frozen all-four hits and hardest added competitor per query and species. Exact retention expectations for uniform subsets without replacement by union of all four threat sets. Reverse roster a diagnostic, overlapping training history and competitors.',[F28])

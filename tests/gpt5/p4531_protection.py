"""Family-disjoint checks, same-color pairs, and prospective nuisance tests."""
import p4524_base
from p4531_competition import *
P31=R31/'protection'
def flag31(k,g):
    return np.array([s[k]=='True'for s in g])
def quiet31(V,dim=1):
    x=np.partition(V,-2,axis=dim)
    return x[:,-1]-x[:,-2]>1e-7
def protection31(q,log):
    m=sites31();sides=sides31(m);r,_=samples29();scores=panel28(G31)
    rows=[];cases=[];stat=[];pan={}
    full=readcsv16(G31);static=readcsv16(S31);native=readcsv16(H31)
    def take(records,pool,method,op):
        return [v for v in records if (v['pool'],v['method'],v['op'])==(pool,method,op)]
    for pool,(ids,ix) in sides.items():
        rs=[r[v]for v in ids];keys=[v['code']for v in rs];n=len(ids)
        groups=np.array([v['family']+'/'+v['genus']for v in rs]);colors=np.array([v['color']for v in rs])
        strong=np.array([v['strong']=='True'for v in rs]);six=m['six'][ids]
        force=groups[:,None]==groups
        pos=np.arange(n);np.fill_diagonal(force,False)
        same=force&(colors[:,None]==colors)
        different=force&~same
        strict=six&strong
        fam=draw14([v['family']for v in rs]);weights=fam/fam.sum(1,keepdims=True)
        cond=take(full,pool,'condition','compete')
        baseline=take(static,pool,'legacy','xy')
        main=flag31('passed',cond)
        for label,table,method,op in [('legacy',static,'legacy','xy'),('lexical',static,'chars','subtract'),
           ('name12',static,'name12','subtract'),('span12',native,'span12','subtract')]+[(v,full,v,'compete')for v in CHOICE31]+[('alone',full,'condition','alone')]:
            t=take(table,pool,method,op)
            need([v['code']for v in t]==keys,'key')
            for metric in ('ordered','passed','rank'):
                a=flag31(metric,cond);b0=flag31(metric,t)
                entry=dict(pool=pool,method=label,metric=metric,n=n,main=int(a.sum()),control=int(b0.sum()),
                    gained=int((a&~b0).sum()),lost=int((b0&~a).sum()))
                ci21(entry,'gain',weights@(a.astype(float)-b0.astype(float)));stat.append(entry)
        for k in CHOICE31:
            L=scores[k];alone,comp=probabilities31(L[ids])
            for op,Y in [('alone',alone),('compete',comp)]:
                v=take(full,pool,k,op)
                passed=flag31('passed',v);ordered=flag31('ordered',v)
                # For the history challenge, average over no rows: take most hazardous observed order.
                cur=Y[:,6932+ids[:,None]*4+np.arange(2)].max(2)
                hist=Y[:,ids[:,None]*2+np.arange(2)]
                new=hist.max(2)
                hits=Y[:,6932+ids[:,None]*4+np.arange(4)].min(2)[pos,pos]
                own=hist[pos,pos].min(1);other=new.copy()
                np.fill_diagonal(other,-1.);np.fill_diagonal(cur,-1.)
                worst=other.max(1);forecast=cur.max(1)
                sameOff=(other>.1)&same;differentOff=(other>.1)&different
                anyAlert=worst>.1;oldAlert=forecast>.1
                hard=passed&strict
                paired=same&hard[:,None]&hard[None,:]
                match=quiet31(other)&quiet31(cur)&(cur.argmax(1)==other.argmax(1))
                inOther=other.copy();inOther[~same]=-1
                statrow=dict(pool=pool,method=k,op=op,n=n,ordered=int(ordered.sum()),passed=int(passed.sum()),
                     joint=int((passed&six).sum()),strict=int(hard.sum()),both=int(paired.sum()//2),bothGenera=len(set(groups[paired.any(1)])),
                     samePairs=int(same.sum()),sameOff=int(sameOff.sum()),differentPairs=int(different.sum()),differentOff=int(differentOff.sum()),
                     protectedOrders=int((own>=.5).sum()),current=int((hits>=.5).sum()),histNeg=int(anyAlert.sum()),histSameNeg=int(sameOff.any(1).sum()),
                     fore=int(oldAlert.sum()),tp=int((oldAlert&anyAlert).sum()),fp=int((oldAlert&~anyAlert).sum()),fn=int((~oldAlert&anyAlert).sum()),
                     sameTop=int((match&anyAlert).sum()),sameTopAll=int(match.sum()),jointCodes=' '.join(keys[i]for i in np.flatnonzero(passed&six)))
                rows.append(statrow)
                if k in ['spelling','condition','noProduct','hybrid']:
                    for i,u in enumerate(ids):
                        cases.append(dict(pool=pool,method=k,op=op,code=keys[i],group=int(m['group'][u]),six=bool(six[i]),curOn=hits[i],
                            historicalOn=own[i],forecast=forecast[i],forecastSpecies=keys[cur[i].argmax()],historicalOff=worst[i],
                            other=keys[other[i].argmax()],sameTop=bool(match[i]),sameMax=inOther[i].max(),sameRivals=int(same[i].sum()),
                            allOn=v[i]['on'],allOff=v[i]['off'],allRival=v[i]['other'],order=bool(ordered[i]),passed=bool(passed[i])))
                if k=='condition':pan[pool+'_'+op]=np.stack([cur,other])
        log(pool,len(rows),len(CHOICE31)*6)
    archive20(P31,**pan)
    return dict(comparisons=stat,limit='Paired family bootstrap, descriptive only. Same color and genus labels used after scoring. Nearest rival challenge uses the same set of other target species, taking max over two scientific orders vs two primary historical orders, no oracle rival supplied. It excludes the 1612 background subjects and additional histories. Full guard always includes both. Strict counts require strong reference and six answers.'),cases,rows
if __name__=='__main__':
    stage31(P31,protection31,'Post hoc error analysis and predeclared paired bootstrap for condition. Existing scientific anchors only to predict most interfering primary historical name. No label masks in scoring. Record >.10 false activations, donor identity and positive min. Separate same genus same and different reference after scoring. Pair counts unordered for joint pass, directed for leakage. No significance claims.',[M31,S31,H31,G31],['p4531_competition.py','p4531_static.py'])

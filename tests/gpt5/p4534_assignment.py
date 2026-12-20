"""Check every gate on identical pairs, including the original first token and outsiders."""
import p4524_base
from p4534_behavior import *
from collections import Counter
def assign34(q,log):
    m=panel28(M34);p=panel28(E34);x=p['x'];D=p['D'];Y=p['Y'];top=p['top'];gold=m['gold'];a,b=m['pair'].T
    c=m['c'];d=m['d'];r=readcsv16(M31);hues=book(M34)['hues']
    # x,y (left,right) use the SAME two colors. Opposite winning sides required.
    center=x.mean(-1);half=D*.5
    diff=gold[a]!=gold[b];two=((half-abs(center))>EPS34).all((1,2))&diff
    need(np.array_equal(two,p['two'].all(1)),'separation')
    raw=p['obs'];tok={token:h for h,v in enumerate(q['design']['choices'])for token in v}
    w=np.array([tok.get(int(z[11]),-1)if z[13]>z[14]else -1 for z in raw.reshape(-1,16)]).reshape(top.shape)
    need(np.array_equal(w,top),'first')
    rank=np.empty_like(Y)
    for k in range(11):rank[...,k]=(Y>=Y[...,k,None]-EPS34).sum(3)
    full=(rank[np.arange(len(gold)),:,:,gold]==1)
    gwin=(full[a]&full[b]).all((1,2));actual=p['both'].all(1)
    order=(D>EPS34).all((1,2))
    rows=[];cases=[];summary=[];log('color',1,2)
    for scope in ['primary','all','strong','strict','shared','dev','devClean','same','sameAll']:
        mask=m['scope_'+scope];G=m['gen'][a]
        def n(u):return int((mask&u).sum())
        sharp=mask&two
        lost=Counter();series=[]
        for t in np.flatnonzero(sharp):
            for h in (a[t],b[t]):
                for k in range(2):
                    for s in range(2):
                        j=int(top[h,k,s])
                        if j!=gold[h]:lost[hues[j]if j>=0 else 'noUniqueColor']+=1
        summary.append(dict(scope=scope,twoPairs=int(sharp.sum()),pairFailuresByToken=dict(lost)))
        rows.append(dict(scope=scope,n=int(mask.sum()),ordered=n(order),centerFailure=n(order&~two&diff),
             bothTwo=n(two),twoGen=len(set(G[sharp])),twoSpecies=len(set(m['pair'][sharp].ravel())),
             groupWinner=n(gwin),groupAndTwo=n(gwin&two),original=n(actual),originalAndTwo=n(actual&two),
             fourBothA=n(p['both'][:,0]),fourBothB=n(p['both'][:,1]),groupAndFirst=n(gwin&actual)))
    for t in np.flatnonzero((m['scope_all']&two)|actual&diff):
        row=dict(left=r[a[t]]['code'],right=r[b[t]]['code'],primary=bool(m['scope_primary'][t]),
          dev=bool(m['dev'][a[t]]),strong=bool(m['strongFlag'][a[t]]and m['strongFlag'][b[t]]),
          family=r[a[t]]['family'],genus=r[a[t]]['genus'],leftColor=hues[c[t]],rightColor=hues[d[t]],
          leftAnswer=names16(top[a[t]]),rightAnswer=names16(top[b[t]]),
          minSeparation=float((half[t]-abs(center[t])).min()),groupWins=int(full[[a[t],b[t]]].sum()),
          firstWins=int((w[[a[t],b[t]]]==gold[[a[t],b[t]],None,None]).sum()))
        cases.append(row)
    log('gate',2,2)
    archive20(A34,half=half,center=center,rank=rank,two=two,ordered=order,actual=actual,group=gwin)
    return dict(lost=summary,limit='Group winner, token winner, pairwise chosen hues and contrast order are distinct. Loss counts repeat species when part of several pairs. Center failure is algebra, not an applied bias correction.'),cases,rows
if __name__=='__main__':stage34(A34,assign34,'No rescoring. Check x>0>y iff half separation > absolute pair center, record failures on 11 groups and original unique-token winners. Separate all, primary, shared, strict and same-hue.',[M34,E34],['p4534_behavior.py','p4534_prediction.py','p4534_features.py'])

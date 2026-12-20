"""Post hoc: distinguish fixed calibration errors from irreducible ordering failures. No operating threshold chosen."""
import p4524_base
from p4526_base import *
from p4526_repanel import U26
B26=R26/'frontier'

def menu26(x,y):
    # Minimum size of a whole-score prefix for each EXACT count of positive examples.
    n=int(y.sum());cost=np.full(n+1,np.inf);cost[0]=0
    if not n:return cost
    order=np.argsort(-x,kind='stable');v=x[order]
    last=np.r_[v[:-1]>v[1:],True]
    length=np.flatnonzero(last)+1
    count=y[order].cumsum()[last]
    np.minimum.at(cost,count,length)
    return cost
def combine26(S,Y):
    C=np.array([0.])
    for row,t in zip(S,Y):
        D=menu26(row,t);E=np.full(len(C)+len(D)-1,np.inf)
        for k in np.flatnonzero(np.isfinite(D)):E[k:k+len(C)]=np.minimum(E[k:k+len(C)],C+D[k])
        C=E
    return C
def limits26(C):
    total=len(C)-1;h=np.arange(len(C))
    use=(h*10>=9*total)&np.isfinite(C)
    ok=(C*9<=10*h)&(h>0)
    return dict(leastWarnings90=int(C[use].min()),maxPrecision90=float(np.max(h[use]/C[use])),
        maxHitsAt90Precision=int(h[ok].max(initial=0)),warningsForAll=int(C[-1]),possible=bool(np.any(ok&use)))
def frontier26(q,log):
    A=np.load(W26/'local/panel.npz');B=np.load(U26/'local/panel.npz')
    tables=[];cases=[];pan={}
    for label,truth,get in [('held',A['all_actual'],lambda key:A['all_'+key]),('old',B['trueRisk'],lambda key:B[key])]:
        G=truth>.1
        for method in ['direct27','ridge27','direct33','ridge33']:
            score=get(method)
            need(score.shape==truth.shape and np.isfinite(score).all(),'aligned')
            top10=(score>np.sort(score,axis=1)[:,-11,None])
            for rule,values in [('uniform',menu26(score.ravel(),G.ravel())),('bySelector',combine26(score,G))]:
                pan[label+'_'+method+'_'+rule]=values
                tables.append(dict(panel=label,method=method,rule=rule,positive=int(G.sum()),total=G.size,
                   need90=(9*int(G.sum())+9)//10,top10Checks=int(top10.sum()),top10Hits=int((top10&G).sum()),**limits26(values)))
            for i,j in zip(*np.where(G)):
                cases.append(dict(panel=label,method=method,selector=i,subject=j,true=truth[i,j],pred=score[i,j],rank=int((score[i]>=score[i,j]).sum()),
                      overall=int((score>=score[i,j]).sum()),top10=bool(top10[i,j])))
        log(label,1 if label=='held'else 2,3)
    # Whether both name registers of the same selector/recipient have violations.
    science=A['aliasOnly_actual']>.10;other=A['scienceOnly_actual']>.10
    need(np.array_equal(science|other,A['all_actual']>.10),'names')
    archive20(B26,**pan)
    log('aliases',3,3)
    return dict(science=int(science.sum()),alias=int(other.sum()),both=int((science&other).sum()),
      limit='Exact in-panel envelopes with ties. A different monotone score per selector still has to take a prefix within each selector. Truth known for the bound only. No calibration retuning, threshold, unseen guarantee, or parameter edit.'),cases,tables
if __name__=='__main__':
    stage26(B26,frontier26,'Post hoc on the warning failure. Count all attainable alert-budget frontiers over one global score prefix or any independent prefix for each of 64 selectors. Include ties in full. For recall>=.90 report least checks and maximum precision, and inversion at precision>=.90. No selected threshold or model rerun. The two panels are never pooled.',[U26,W26],['p4526_trace.py','p4526_repanel.py','p4526_forecast.py'])

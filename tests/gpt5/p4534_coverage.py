"""Power check: could even reassigning whole four-query bundles produce a hit?"""
import p4524_base
from p4534_specificity import *
Q34=R34/'coverage'
def coverage34(q,log):
    m=panel28(M34);e=panel28(E34);f=panel28(V34);P=f['mapping'];z=f['top']
    mask=m['scope_primary'];i,j=m['pair'][mask].T;g=m['gold'];gen=m['gen'];hues=book(M34)['hues']
    top=e['top'];u=e['Y']
    B=np.where(u.max(-1)>np.partition(u,-2,axis=-1)[...,-2],u.argmax(-1),-1)
    rows=[];cases=[];pan={};limits=[]
    for key,ans in [('token',top),('group',B)]:
        one=ans[:,0,0]
        stable=np.where((ans==one[:,None,None]).all((1,2))&(one>=0),one,-1)
        pan[key]=stable
        for label,sub in [('evaluation',np.flatnonzero(~m['dev'])),('eligible',z),('development',np.flatnonzero(m['dev']))]:
            hit=stable[sub]==g[sub];x=stable[sub];ok=x>=0
            data={}
            for c in np.unique(gen[sub]):
                t=sub[gen[sub]==c];s=stable[t];truth=g[t]
                data[c]=[len(set(truth)),len(set(s[s>=0])),len(set(s[s==truth]))]
            counts=np.array(list(data.values()))
            rows.append(dict(measure=key,scope=label,n=len(sub),stable=int(ok.sum()),correct=int(hit.sum()),genera=len(data),
                 stableWhite=int((x==hues.index('white')).sum()),multiGold=int((counts[:,0]>=2).sum()),
                 multiStable=int((counts[:,1]>=2).sum()),multiCorrect=int((counts[:,2]>=2).sum())))
        loc1=np.searchsorted(z,i);loc2=np.searchsorted(z,j);a=stable[i];b=stable[j]
        both=(a>=0)&(b>=0);distinct=both&(a!=b)
        possible=np.zeros(len(i),bool);expect=0.
        for k in np.unique(gen[z]):
            h=gen[i]==k;sub=z[gen[z]==k];n=len(sub)
            N=np.bincount(stable[sub][stable[sub]>=0],minlength=11)
            match=N[g[i[h]]]*N[g[j[h]]]
            expect+=float(match.sum()/(n*(n-1)));possible[h]=match>0
            cases.append(dict(measure=key,genus=str(k),species=n,pairs=int(h.sum()),possible=int((match>0).sum()),
                    stable=int((stable[sub]>=0).sum()),colors='|'.join(hues[t]for t in np.flatnonzero(N)),
                    stableDiff=int(distinct[h].sum()),pairHits=int(((a[h]==g[i[h]])&(b[h]==g[j[h]])).sum())))
        shuffled=stable[z][P]==g[z]
        count=np.empty(len(P),int)
        for start in range(0,len(P),256):
            ok=shuffled[start:start+256]
            count[start:start+len(ok)]=(ok[:,loc1]&ok[:,loc2]).sum(1)
        need(int(count[0])==int(((a==g[i])&(b==g[j])).sum()),'agreement')
        pan[key+'Counts']=count;pan[key+'Possible']=possible
        limits.append(dict(key=key,pairs=len(a),stableBoth=int(both.sum()),stableDifferent=int(distinct.sum()),
                stableSame=int((both&~distinct).sum()),hits=int(count[0]),possible=int(possible.sum()),
                eligibleGenera=len(set(gen[i[possible]])),expected=expect,randomMean=float(count[1:].mean()),randomZero=float((count[1:]==0).mean())))
        log(key,len(limits),2)
    archive20(Q34,**pan)
    return dict(limits=limits,limit='Post hoc eligibility, not an intervention. Both distinct reference hues must occur among the stable outputs of the candidate genus for a reassignment to work. Per-pair feasibility is not simultaneous. Conditions on this sample and scoring rule, so no inference of absence outside it.'),cases,rows
if __name__=='__main__':
    stage34(Q34,coverage34,'Power diagnostic after zero all-8. Keep complete output bundles. For each primary pair count whether any within-genus permutation of eligible responses can supply both stable colors. Exact expected hits plus 8192 linked draws. Compare group and original strict winner.',[E34,M34,V34],['p4534_specificity.py','p4534_contrast.py','p4534_behavior.py','p4534_prediction.py','p4534_features.py'])

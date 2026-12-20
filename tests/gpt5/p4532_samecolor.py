"""Fixed same-reference-color support blocks. Exact combinatorial null by convolution."""
import itertools,math
from collections import Counter
import p4524_base
from p4532_permutation import *
D32=R32/'samecolor'
def identical32(q,log):
    m=panel28(M32);r,z=samples29();s=panel28(F32);u=idx32()
    B=panel28(B32);P=panel28(U32)
    i,j=P['ii'],P['jj'];same=z['gold'][i]==z['gold'][j];clean=P['clean'][0]
    six=m['six'][i]&m['six'][j]
    t=m['tokens'];off=m['offsets']
    def st(x):return set(t[off[x]:off[x+1]])
    a=[st(v)|st(w)for v,w in zip(u[0,:,0],u[1,:,0])]
    c=[st(v)for v in u[2,:,0]]
    groups={}
    for n in np.flatnonzero(same):
        k=i[n];key=(r[k]['family'],r[k]['genus'],int(z['gold'][k]))
        groups.setdefault(key,[]).append(n)
    ways=math.prod(math.factorial(len(set(i[g])|set(j[g])))for g in groups.values())
    need(ways==7644119040 and same.sum()==41,'design')
    rows=[];cases=[];pan={}
    # Paired gain at equal base representation, plus prespecified descriptive slices.
    for name,mask in [('all',same|~same),('clean',clean),('same',same),('sameClean',same&clean),('different',~same)]:
        labels=[r[h]['family']for h in i[mask]]
        W=draw14(labels);v=P['native'][0,mask];base=P['mean'][0,mask];delta=v.astype(float)-base
        row=dict(group=name,n=len(labels),families=len(set(labels)),native=int(v.sum()),mean=int(base.sum()),
              spelling=int(P['spelling'][0,mask].sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),
              bothSix=int(six[mask].sum()),nativeSix=int((v&six[mask]).sum()))
        ci21(row,'nativeGain',W@delta/W.sum(1))
        cases.append(row)
    for mnum,method in enumerate(['spelling','mean','native','align']):
        L=s[method][2]
        # All joint permutations within family x genus x reference flower color.
        total=Counter({(0,0,0):1})
        for key,g in groups.items():
            members=sorted(set(i[g])|set(j[g]))
            p=np.array(list(itertools.permutations(members)))
            left=p[:,np.searchsorted(members,i[g])];right=p[:,np.searchsorted(members,j[g])]
            R=np.arange(len(g))
            gap=L[i[g]][:,u[2]]-L[j[g]][:,u[2]]
            hit=(gap.min(-1)[R,left]>1e-7)&(gap.max(-1)[R,right]<-1e-7)
            possible=np.array([[not((a[i[h]]|a[j[h]])&C)for C in c]for h in g])
            keep=possible[R,left]&possible[R,right]
            need(np.array_equal(keep[0],clean[g]) and np.array_equal(hit[0],P[method][0,g]),'base')
            hist=Counter(zip(hit.sum(1).tolist(),(keep&hit).sum(1).tolist(),keep.sum(1).tolist()))
            out=Counter()
            for (x,y,b),v in hist.items():
                for (xx,yy,bb),w in total.items():out[x+xx,y+yy,b+bb]+=v*w
            total=out
        need(sum(total.values())==ways and min(k[2]for k in total)>0,'exact')
        pan[method]=np.array([(*k,v)for k,v in sorted(total.items())],dtype=np.int64)
        for mode,mask in [('same',same),('sameClean',same&clean)]:
            n=int(mask.sum());count=int(P[method][0,mask].sum())
            nom=[(h,41,w)if mode=='same'else(tot,b,w)for (h,tot,b),w in total.items()]
            extreme=sum(w for h,b,w in nom if h*n>=b*count)
            rows.append(dict(method=method,group=mode,n=n,paired=count,space=ways,extreme=extreme,p=extreme/ways,
                 adjust8=min(1.,8*extreme/ways),null=sum(w*h/b for h,b,w in nom)/ways))
        log(method,mnum+1,4)
    archive20(D32,**pan)
    return dict(blocks=len(groups),ways=ways,limit='Exploratory post hoc subanalysis, assignments within genus and recorded color exchangeable under the null. Exact distribution by convolution, not new observations. Color used only to audit, not as predictor. 8-test adjustment internal to this subanalysis. Separate paired family intervals for native minus mean.'),cases,rows
if __name__=='__main__':
    stage32(D32,identical32,'Check whether common-name performance survives same-genus same recorded color. Condition reassignment on both, change eligibility every time. Exact distribution of all hits, nonoverlap hits and eligible count. One-sided tails for 4 models x 2 masks. Separately compare extra inputs in native vs span mean by paired family interval.',[U32,M32,B32,F32],['p4532_permutation.py','p4532_siblings.py','p4532_transfer.py'])

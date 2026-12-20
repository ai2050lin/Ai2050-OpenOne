"""Within-genus four-cell color differences and reference shuffles; positive does not imply correct top answer."""
import p4524_base  # Initialize legacy imports before adding another level on Windows.
from p4525_behavior import *

def distribution25(m,y,X,w,indices):
    # Permute reference values on WHOLE species, preserve cluster counts and all four linked outputs.
    # Order of summation is pairs within each genus, then equal weight across genera.
    rng=np.random.default_rng(4525);mat=[];families=[]
    for (family,_),ids in bygen17(m,indices):
        colors=y[ids];n=len(ids)
        if len(set(colors))<2:continue
        a,b=np.triu_indices(n,1);i,j=ids[a],ids[b];col=np.arange(len(a))
        labels=colors[np.vstack([np.arange(n),rng.random((4096,n)).argsort(1)])]
        u=labels[:,a];v=labels[:,b];dif=u!=v;cnt=dif.sum(1)
        need(cnt.min()>0 and np.ptp(cnt)==0,'permutation composition')
        # subjects x names x orders x possible reference A x possible reference B
        first=X[i,:,:,:,None]-X[i,:,:,None,:]
        second=X[j,:,:,None,:]-X[j,:,:,:,None]
        D=first+second
        def score(t):
            return (t[col,u,v]*dif).sum(1)/cnt
        strict=(D>0).all((1,2));back=(D<0).all((1,2))
        both=((first>0)&(second>0)).all((1,2))
        same=(w==w[:,:1,:1]).all((1,2))
        good=np.where(same,w[:,0,0],-1)
        exact=((good[i]==u)&(good[j]==v)&dif).sum(1)/cnt
        measures=[score(strict),score(back),score(both),exact,score(D.mean((1,2))),score((D>0).mean((1,2))),
            score((D[:,0]>0).all(1)),score((D[:,1]>0).all(1))]
        mat.append(np.column_stack(measures));families.append(family)
    return np.array(mat),families

def contrast25(q,log):
    m,fields,z,y,w,f,masks=data25(q)
    X=z[:,:,:,:11].astype(float)
    Z=np.load(V25/'local/panel.npz');pairs=Z['pairs'];a,b=pairs.T;P=pairs[y[a]!=y[b]]
    i,j=P.T
    first=X[i,:,:,y[i]]-X[i,:,:,y[j]]
    second=X[j,:,:,y[j]]-X[j,:,:,y[i]]
    D=first+second;exact=Z['correct'][i]&Z['correct'][j]
    both=((first>0)&(second>0)).all((1,2));fw=(D>0).all((1,2));rv=(D<0).all((1,2))
    cases=[]
    for h,(u,v)in enumerate(P):
        left,right=m['a'][u],m['a'][v]
        cases.append(dict(A=left['taxon'],B=right['taxon'],aliasA=left['alias'],aliasB=right['alias'],colorA=left['color'],colorB=right['color'],
          family=left['family'],genus=left['genus'],strong=bool(masks['strong'][[u,v]].all()),disjoint=bool(masks['disjoint'][[u,v]].all()),
          sciNP=D[h,0,0],sciPN=D[h,0,1],aliasNP=D[h,1,0],aliasPN=D[h,1,1],
          allPositive=bool(fw[h]),allNegative=bool(rv[h]),bothPrefer=bool(both[h]),bothExact=bool(exact[h])))
    log('signed margins',1,5)
    measures=['forward','backward','individual','exact','meanD','cell','scientific','alias']
    summary=[];pan={};gates={}
    for idx,(key,mask) in enumerate(masks.items()):
        use=mask[i]&mask[j]
        if not use.any():continue
        tab,families=distribution25(m,y,X,w,np.flatnonzero(mask))
        need(len(tab)==len(groups20(m,P[use])),'groups')
        mean=tab.mean(0);n=len(tab);F=len(set(families))
        anchor=np.column_stack([fw,rv,both,exact,D.mean((1,2)),(D>0).mean((1,2)),(D[:,0]>0).all(1),(D[:,1]>0).all(1)])
        check=np.stack([anchor[use][ix].mean(0)for k,ix in groups20(m,P[use])])
        need(abs(check-tab[:,0]).max()<1.e-9,'algebra')
        pan[key]=mean
        draws=draw14(families)
        def bootstrap(A):return draws@A/draws.sum(1,keepdims=True)
        true=bootstrap(tab[:,0]);gap=bootstrap(tab[:,0]-tab[:,1:].mean(1))
        row=dict(scope=key,pairs=int(use.sum()),genera=n,families=F,fw=int(fw[use].sum()),rv=int(rv[use].sum()),
           prefer=int(both[use].sum()),correct=int(exact[use].sum()),correctOutsidePrefer=int((exact&~both&use).sum()),
           constantWrong=int((use&fw&~both).sum()))
        for k,label in enumerate(measures):
            ci21(row,label,true[:,k]);ci21(row,label+'Diff',gap[:,k])
            row[label+'Null']=float(mean[1:,k].mean())
            row[label+'P']=float((mean[:,k]>=mean[0,k]-1.e-12).mean())
        row['support']=bool(n>=20 and F>=10)
        row['passDirection']=row['support']and row['forwardDiff']>=.05 and row['forwardP']<.025
        if key in ('all','strong','held'):gates[key]=row['passDirection']
        summary.append(row)
        if idx%4==0:log(key,2+idx//4,5)
    archive20(C25,pairs=P,A=first,B=second,D=D,exact=exact,**pan)
    return dict(total=len(P),criteria=gates,orientationPass=all(gates.get(k,False)for k in ('all','strong','held')),
        limit='Reference label shuffles within genus assume conditional exchangeability. Multiple subgroup diagnostics. Forward in all four does not imply both plants prefer their own color or any absolute correct answer. Unique reference first tokens and group logsumexp are distinct outcomes.'),cases,summary

if __name__=='__main__':
    stage25(C25,contrast25,'Per capture plan. Hold the explicit reference alternatives out of the model. Pair direction, individual preference against paired color, strict first token. Also record reverse direction. Equal genera, family cluster intervals of observed and paired observed-minus-shuffled mean. Permutation includes true labeling, one-sided. Require all 3 prespecified gates jointly.',[V25,G25,N25],['p4525_capture.py','p4525_behavior.py'])

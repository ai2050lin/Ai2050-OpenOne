"""Balanced, post-hoc diagnostic. Two disjoint same-hue pairs per genus, reciprocal color assignments."""
import p4524_base
from p4536_natural import *
J36=R36/'quartet'
FOUR36=dict(status='Exposed families. Added after axis comparison, not confirmatory. All four cross-name token unions must be disjoint. Form AB=c and EF=d, c<d, same genus. Same cases, physical axes and prompts for correct and reversed labels. Average first within genus/hue pair, then genus, bootstrap families.',
  level='Mean of (c-d) for AB minus mean for EF signed over both names and orders. Also require min(AB)>max(EF) for complete separation. No direct use of other colors in level. Repeat with spelling-only fit and its residual for descriptive attribution only.',
  specificity='For each of nine common foil hues h outside c,d, compute V(A,B;c,h) = joint cross-name order match minus reversed for logit c-h. Mean of V(AB;c,h) and V(EF;d,h) vs V(AB;d,h) and V(EF;c,h). This keeps c,d frequency, genus and items identical. Do not select h. Criterion positive lower interval for own minus other only diagnostic. Non-rejection is not equivalence.')
def four36(q,log):
    p=panel28(M36);m=panel28(M34);z=panel28(E34);y=m['gold'];g=m['gen'];f=m['family']
    clean={tuple(t)for t in p['triple'][p['primary']]}
    pairs=defaultdict(set)
    for i,j,k in clean:pairs[g[i]].add((i,j))
    a=[]
    for gen,group in sorted(pairs.items()):
        ordered=sorted(group)
        for i,j in ordered:
            for k,l in ordered:
                if y[i]<y[k]and (i,j,k)in clean and(i,j,l)in clean and(k,l,i)in clean and(k,l,j)in clean:
                    a.append((i,j,k,l))
    a=np.array(a);i,j,k,l=a.T;c=y[i];d=y[k]
    need((c<d).all()and (y[j]==c).all()and(y[l]==d).all(),'labels')
    allfour=panel28(B35)['any0'].reshape(-1,4).all(1)[a].all(1)
    need(not allfour.any(),'impossible')
    key=np.vstack([np.stack([i,j,c,d],1),np.stack([k,l,d,c],1)])
    unique,idx=np.unique(key,axis=0,return_inverse=True)
    I,J,C,D=unique.T
    foils=np.array([[z for z in range(11)if z not in {t,u}]for t,u in zip(C,D)])
    masks=dict(primary=np.ones(len(a),bool),strong=p['strongItem'][a].all(1),conservative=p['conservativeItem'][a].all(1),
      noHint=~m['possible'][a].any(1),noWhiteYellow=d<9,withWhiteYellow=d>=9)
    bundle=dict(quartets=a,c=c,d=d,unique=unique,**masks)
    cases=[];rows=[];counts={}
    log('quartets',len(a),len(a))
    for e,field in enumerate(['observed','spelling','residual']):
        Y=z['Y']if e==0 else panel28(F34)['lexFit']if e==1 else z['R']
        diff=Y[I]-Y[J]
        def gain(t):
            hue=np.take_along_axis(diff,t[:,None,None,None],axis=-1)
            foil=np.take_along_axis(diff,foils[:,None,None,:],axis=-1)
            s=sign36(hue-foil);b=s[:,0]*s[:,1]
            v=((b==1).all(1).astype(float)-(b==-1).all(1)).mean(-1)
            return (v[idx[:len(a)]]+v[idx[len(a):]])/2
        V=gain(C);U=gain(D)
        X=np.stack([Y[t,:,:,c]-Y[t,:,:,d]for t in a.T],-1)
        A=X[...,:2];B=X[...,2:];gap=A.mean(-1)-B.mean(-1)
        def ok(r):return (r>EPS36).all((1,2))
        level=ok(gap);flip=ok(-gap)
        sep=ok(A.min(-1)-B.max(-1));rev=ok(B.min(-1)-A.max(-1))
        vals=dict(own=V,swapped=U,adv=V-U,level=level,levelSwap=flip,levelNet=level.astype(float)-flip,
           separate=sep,separateSwap=rev,separateNet=sep.astype(float)-rev,absolute=ok(A.min(-1))&ok(-B.max(-1)))
        vec=np.stack(list(vals.values()),1);bundle[field]=vec
        for name,mask in masks.items():
            if not mask.any():
                counts[name]=dict(quartets=0);continue
            groups,start,gn=np.unique(g[i[mask]],return_inverse=True,return_index=True)
            fam=f[i[mask][start]]
            ends,which,size=np.unique(np.stack([gn,c[mask],d[mask]],1),return_inverse=True,return_counts=True,axis=0)
            weights=1./(size[which]*np.bincount(ends[:,0])[gn])
            need(np.allclose(np.bincount(gn,weights=weights),1),'weights')
            agg=np.stack([np.bincount(gn,weights=weights*w)for w in vec[mask].T],1)
            W=draw14(fam);W/=W.sum(1,keepdims=True);est=W@agg
            counts[name]=dict(quartets=int(mask.sum()),species=len(np.unique(a[mask])),genera=len(groups),families=len(set(fam)),huePairs=len(ends))
            row=dict(scope=name,field=field,**counts[name])
            for h,label in enumerate(vals):ci21(row,label,est[:,h])
            row['mde']=float(2.8*est[1:,2].std(ddof=1))
            rows.append(row)
            for h,gen in enumerate(groups):cases.append(dict(scope=name,field=field,genus=gen,family=fam[h],**dict(zip(vals,agg[h]))))
        log(field,e+1,3)
    archive20(J36,**bundle)
    return dict(rule=FOUR36,counts=counts,fields=list(vals),ceiling=int(allfour.sum()),note='Spelling is the train-only letter kernel fit for that same name. Its residual is a measured statistic, not a retrained model. No grade on full-word behavior from the restricted scores.'),cases,rows
if __name__=='__main__':stage36(J36,four36,FOUR36,[M36,N36,R36/'axis'],['p4536_natural.py','p4534_prediction.py'])

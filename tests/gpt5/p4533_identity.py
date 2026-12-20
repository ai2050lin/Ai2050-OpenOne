"""Does the output advantage survive a within-genus, same-hue counterexample?"""
import p4524_base
from p4533_profiles import *
H33=R33/'identity'
def compare33(q,log):
    m=panel28(M33);a,_=panels33(m,'development');i,b=panels33(m,'evaluation')
    r,p=samples29();g=p['gold'][i];gen=m['gen'][i]
    v=p['obs'][:164,:,:,:11].astype(float)
    z=v-v.mean(3,keepdims=True);S=panel28(E33)['evaluationPositive'][:,:,1]
    Q=panel28(C33)
    idx=np.arange(len(i));same=(gen[:,None]==gen)&(g[:,None]==g)&~np.eye(len(g),dtype=bool)
    valid=same.any(1);ix=idx[valid];G=same[valid]/same[valid].sum(1,keepdims=True)
    dev=[];sameColor=[];own=[];maeVec=[];other=[];otherVec=[];shuffle=[];raw=[]
    for k in range(3):
        pred=Q['average'+str(k)]
        need(abs(pred-z[i][:,np.arange(3)!=k].mean(1)).max()<1.e-9,'copy')
        Y=z[i,k];D=z[a,k]
        center=np.broadcast_to(D.mean(0),Y.shape)
        dev.append(abs(gap33(center,g)-S[k]))
        # A selected hue baseline uses registered color only as diagnostic; no color provided to the network.
        hue=np.stack([D[p['gold'][a]==h].mean(0) if np.any(p['gold'][a]==h)else D.mean(0)for h in g])
        sameColor.append(abs(gap33(hue,g)-S[k]))
        H=gap33(pred,g)
        own.append(abs(H-S[k]));maeVec.append(abs(pred-Y).mean((1,2)))
        other.append((G*abs(H[None,:]-S[k,ix,None])).sum(1))
        otherVec.append((G*abs(pred[None]-Y[ix,None]).mean((2,3))).sum(1))
        raw.append(H)
    dev,sameColor,own,maeVec,other,otherVec,raw=map(np.stack,(dev,sameColor,own,maeVec,other,otherVec,raw))
    rows=[];cases=[];ran=[];W=family33(i[ix]);W0=family33(i)
    for name,ok in [('all',np.arange(3)),('current',[0]),('historical',[1]),('common',[2])]:
        for kind,x,y in [('devMeanProfile',own,dev),('devColorProfile',own,sameColor),
                         ('sameGenusColorGap',own[:,ix],other),('sameGenusColorVector',maeVec[:,ix],otherVec)]:
            w=W0 if kind.startswith('dev')else W
            A=x[ok].mean(0);B=y[ok].mean(0)
            row=dict(role=name,method=kind,n=len(A),own=float(A.mean()),control=float(B.mean()),wins=int((A<B).sum()))
            ci21(row,'gain',w@(B-A));rows.append(row)
    for j,t in enumerate(ix):
        for k,role in enumerate(ROLE32):
            cases.append(dict(code=r[i[t]]['code'],role=role,other='|'.join(r[i[x]]['code']for x in idx[same[t]]),
                margin=S[k,t],forecast=raw[k,t],ownError=own[k,t],otherError=other[k,j],profileError=maeVec[k,t],otherProfileError=otherVec[k,j]))
    log('controls',1,2)
    # Re-pair H and C independently within each genus/hue, recompute the
    # three two-support predictions after EACH shuffle, with linked prompt orders.
    n=8192;rng=np.random.default_rng(43353)
    R=np.tile(idx[None,:,None],(n+1,1,3))
    groups={}
    for t in ix:groups.setdefault((gen[t],int(g[t])),[]).append(t)
    gapSum=np.zeros((n+1,3));vecSum=gapSum.copy()
    for (key,color),ls in groups.items():
        h=np.array(ls)
        for k in (1,2):R[1:,h,k]=h[np.argsort(rng.random((n,len(h))),axis=1)]
        # tiny table for every target x first donor x second donor combination
        for k in range(3):
            t1,t2=np.delete(np.arange(3),k)
            A=z[i[h],t1];B=z[i[h],t2];T=z[i[h],k]
            H=.5*(A[:,None]+B[None])
            val=gap33(H.reshape(-1,2,11),np.full(len(h)**2,color)).reshape(len(h),len(h))
            gap=abs(val[None]-S[k,h,None,None])
            vec=abs(H[None]-T[:,None,None]).mean((3,4))
            J=np.searchsorted(h,R[:,h])
            use=(J[:,:,k],J[:,:,t1],J[:,:,t2])
            # Other-donor mean vs own, inside each permuted block.
            for src,tot in [(gap,gapSum),(vec,vecSum)]:
                A1=src[use].sum(1)
                total=src.sum(0)[use[1],use[2]].sum(1)
                tot[:,k]+=(total-len(h)*A1)/(len(h)-1)/len(ix)
    for name,v,x,y in [('gap',gapSum,own[:,ix],other),('vector',vecSum,maeVec[:,ix],otherVec)]:
        need(abs(v[0]-(y-x).mean(1)).max()<1e-8,'shuffle observed')
        for label,t in [('all',v.mean(1)),('common',v[:,2])]:
            tail=int((t>=t[0]-1e-10).sum())
            ran.append(dict(metric=name,scope=label,observed=float(t[0]),null=float(t[1:].mean()),
               p=tail/(n+1),adj4=min(1.,4*tail/(n+1))))
    log('permutations',2,2)
    archive20(H33,ix=ix,own=own,other=other,profile=maeVec,donor=otherVec,raw=raw,gapSum=gapSum,vecSum=vecSum,assignment=R.astype(np.int16))
    return dict(subjects=len(ix),families=len(set(r[i[t]]['family']for t in ix)),blocks=len(groups),
       random=ran,limit='Post hoc, 8192 reassignments. Condition on genus and registered hue. Compare to uniform donor within each block, not the best donor. Mean absolute error, averages by subject. Conditional controls may use true hue in scoring and donor selection only. Not a universal identity test.'),cases,rows
if __name__=='__main__':stage33(H33,compare33,'Post hoc. Compare predicted 11-way profiles to a constant dev mean and a color-conditioned mean. Within 13 genus/hue blocks, test own two-name predictions vs equal-weight other donors. Re-pair history and common jointly across all folds, 8192 trials plus observed, two metrics x all and common.',[M33,C33,E33],['p4533_profiles.py','p4533_forecast.py','p4533_surfaces.py'])

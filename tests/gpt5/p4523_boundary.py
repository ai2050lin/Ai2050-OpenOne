"""Exploratory, same data as P4523 address. Name and jointly visible positions vs answer."""
from p4523_address import *

def boundary23(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,panel=data23(q)
    n=len(ids);idx=np.arange(n);old=lookup[tr]
    src0=np.load(A23/'local/panel.npz')
    pair=src0['pairs'];i,j=pair.T;stable=src0['stable']
    names=ids+lookup[te].tolist()+extra+lookup[te].tolist()+old.tolist()
    heldNames=[items[u]['taxon']for u in names]
    need(len(set(heldNames))==2055,'coverage')
    record={};fit={};summary=[];cases=[];pan={}
    for l in (12,34):
        fn='hs%d.npy'%l
        for d in [DG,OD,RD,D16,D21]:files15(d,[fn])
        raw=po.load15(qs,l).reshape(-1,2,2,4,5120)
        add=po.combine15(rows,np.load(D21/fn),np.load(RD/fn)).reshape(n,3,2,4,5120)
        test=join16(m,l)[f[te][:,:,[2,3,4]]].transpose(0,2,1,3,4)
        # The third NP frame shares the prefix through the separator with train frame 1.
        # Both PN prompts coincide through that separator, so at most one truly shifted prefix.
        H=np.concatenate([add,test])
        check=np.array_equal(raw[ids+lookup[te].tolist(),1,:,:3],H[:,0,:,:3])
        need(check and np.array_equal(H[:,1,:,:3],H[:,2,:,:3]),'repeated causal prefix')
        for pos,label in ([(0,'name12')]if l==12 else [(0,'name34'),(2,'joint34'),(3,'answer34')]):
            A=unit23(B17(raw[:,:,:,pos]).astype(float))
            B=unit23(B17(H[:,:,:,pos]).astype(float))
            X=A[ids].reshape(-1,5120);Y=np.repeat(np.eye(n),4,0)
            C=A[old].reshape(-1,5120)
            K,err=fit_address23(np.vstack([X,C]),np.vstack([Y,np.zeros((len(C),n))]))
            V=probe23(K,B)
            V0=probe23(K,A[np.r_[extra,lookup[te],old]])
            if label=='answer34':need(abs(K-src0['34_background_W']).max()<1e-8,'replication')
            fit[label]=dict(maxTrainingError=err,medianNorm=float(np.median(np.linalg.norm(K,axis=1))))
            record[label]=V,V0
            pan[label+'_W']=K
            log(label,len(fit),5)
    # Predetermined conjunction; both branches fitted without seeing the protection scores.
    record['product']=tuple(a*b for a,b in zip(record['name12'],record['answer34']))
    for label,(V,V0)in record.items():
        target=V[idx,idx].min((1,2))
        minimumPN=V[idx,idx,1:].min((1,2))
        signed=np.column_stack([V.max((2,3)),V0.max((2,3))]);signed[idx,idx]=-np.inf
        peak=signed.max(1);who=signed.argmax(1)
        other=np.column_stack([np.abs(V).max((2,3)),np.abs(V0).max((2,3))]);other[idx,idx]=0
        leak=other.max(1)
        sep=target>peak+1.e-7
        midpoint=(target>=.5)&(peak<.5)
        strict=(target>=.5)&(leak<=.1)
        neighbor=(target[i]>=.5)&(target[j]>=.5)&(other[i,j]<=.1)&(other[j,i]<=.1)
        strictNear=(target>=.5)&(other[:,:517].max(1)<=.1)
        pan[label+'_target']=target;pan[label+'_max']=peak;pan[label+'_other']=leak;pan[label+'_limiting']=who
        for b,r in enumerate(ids):
            cases.append(dict(method=label,selector=items[r]['taxon'],minTarget=target[b],minPN=minimumPN[b],
                largestSigned=peak[b],offender=heldNames[who[b]],maxOther=leak[b],gap=target[b]-peak[b],rankSeparated=bool(sep[b]),threshold=bool(midpoint[b]),passed=bool(strict[b])))
        for scope,mask in [('all',np.ones(len(i),bool)),('ten',stable)]:
            def count23(a):return int((mask&a[i]&a[j]).sum())
            summary.append(dict(method=label,scope=scope,n=int(mask.sum()),target=count23(target>=.5),peer=int((neighbor&mask).sum()),
                full=count23(strict),held517=count23(strictNear),separable=count23(sep),fixedHalf=count23(midpoint),
                single64=int(strict.sum()),rank64=int(sep.sum()),fixed64=int(midpoint.sum()),
                medianMin64=float(np.median(target)),medianPeak64=float(np.median(peak)),medianAbs64=float(np.median(leak))))
    archive20(AUX23,**pan,order=np.array(names),ids=ids)
    log('bounds',5,5)
    return dict(fit=fit,distinct=len(set(heldNames)),note='Exploratory after forecast and risk. No new family claim. Each receiver saw four or ten questions. Repeated prefixes are anchors. No deployed threshold, no external lookup at model inference, no inference beyond the tested directions. Rank upper bound only. Single64 values use all 64 selectors.'),cases,summary

AUX23=ROOT23/'boundary'
if __name__=='__main__':
    stage23(AUX23,boundary23,'Exploratory diagnosis on old names, not candidate confirmation. Strict gate unchanged; 163 real background species four old forms. Compare hs12 and hs34 name-end, hs34 separator after both roles, hs34 answer, and fixed product hs12 name by hs34 answer. PN newer prefix only, report within-NP equality. Full panel includes 163 training controls at old forms. If minimum target <= maximum signed non-target, even a nondecreasing transformation of that score cannot reach the strict gate. Report rank upper bound and fixed midpoint diagnostic, no fit on held responses.',[A23],['p4523_risk.py','p4523_address.py'])

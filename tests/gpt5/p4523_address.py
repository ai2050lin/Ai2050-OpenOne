"""Collateral constraints on an external linear probe. Never patches a model."""
from p4523_risk import *
from scipy.linalg import solve_triangular

def fit_address23(X,Y):
    # Minimum norm in the original coordinates; reduced QR avoids squaring conditioning.
    A,R=np.linalg.qr(X.T,mode='reduced')
    W=(A@solve_triangular(R.T,Y,lower=True)).T
    err=float(abs(W@X.T-Y.T).max())
    need(err<1.e-7,'fit')
    return W,err

def address23(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,panel=data23(q)
    known={items[j]['family'] for j in ids}|{m['a'][j]['family']for j in tr}
    outside=np.array([items[j]['family']not in known for j in extra])
    need(outside.any()and not set(np.array(extra)[outside])&set(lookup),'new protection families')
    W0=winner15(z,q);y=np.array([items[j]['gold'] for j in ids])
    ok=(W0==y[:,None,None]).all((1,2))
    ij=panel['pairs'];i,j=ij.T;both=ok[i]&ok[j]
    need(both.sum()==48,'eligibility')
    cases=[];summary=[];checks={};joint={};data={}
    n=len(ids);idx=np.arange(n)
    for it,l in enumerate([34,27]):
        old=old23(qs,l)
        XX=old[ids].reshape(-1,5120);YY=np.repeat(np.eye(n),4,0)
        control=old[lookup[tr]].reshape(-1,5120)
        new=po.combine15(rows,np.load(D21/f'hs{l}.npy'),np.load(RD/f'hs{l}.npy')).reshape(n,3,2,4,5120)
        Z=unit23(B17(new[:,:,:,3]).astype(float))
        test=unit23(B17(join16(m,l)[f[te][:,:,[2,3,4]],3]).transpose(0,2,1,3).astype(float))
        prev=panel[str(l)+'_dual']
        # Added control: same number of independent random constraints, no extra state labels.
        rnd=np.random.default_rng(4523+l)
        for r,mode in enumerate(('dual','background','random')):
            X,Y=XX,YY
            if mode!='dual':
                X=np.vstack([X,control if mode=='background'else unit23(rnd.standard_normal(control.shape))])
                Y=np.vstack([Y,np.zeros((len(control),n))])
            W,err=fit_address23(X,Y)
            B=probe23(W,Z);V=probe23(W,test)
            trainMax=float(abs(probe23(W,old[lookup[tr]])).max())
            if mode=='dual':
                need(abs(B-prev[:,:n]).max()<1e-7 and abs(V-prev[:,n:]).max()<1e-7,'P4521 match')
            if mode=='background':need(trainMax<1.e-7,'control')
            # Old frames only for the wider 1375, which have never constrained these weights.
            outer=np.abs(probe23(W,old[extra])).max((2,3))
            oldEval=np.abs(probe23(W,old[lookup[te]])).max((2,3))
            signed=B[idx,idx];selfmin=signed.min((1,2))
            inside=np.abs(B).max((2,3));inside[idx,idx]=0.
            companion=np.maximum(inside[i,j],inside[j,i])
            held=np.abs(V).max((2,3))
            worst=np.column_stack([inside,held,outer,oldEval])
            who=np.array(ids+lookup[te].tolist()+extra+lookup[te].tolist())
            top=worst.argmax(1);peak=worst[idx,top]
            strength=np.minimum(selfmin[i],selfmin[j])
            heldMax=held.max(1)
            local=(strength>=.5)&(companion<=.1)
            priorPeak=np.maximum(heldMax,inside.max(1))
            priorOK=(selfmin>=.5)&(priorPeak<=.1)
            fullOK=(selfmin>=.5)&(peak<=.1)
            feasible=selfmin>=5*peak
            # A positive scalar cannot change the ratio of worst leakage to minimum target.
            key=str(l)+'_'+mode
            checks[key]=dict(fitError=err,rows=len(X),maxDiscovery=trainMax,medianNorm=float(np.median(np.linalg.norm(W,axis=1))))
            data[key+'_W']=W;data[key+'_self']=signed;data[key+'_inside']=inside
            data[key+'_held']=held;data[key+'_outer']=outer;data[key+'_heldOld']=oldEval
            for tag,mask in [('all',np.ones(len(i),bool)),('ten',both)]:
                s=dict(layer=l,method=mode,scope=tag,pairs=int(mask.sum()),
                    bothTarget=int((mask&(strength>=.5)).sum()),pairSafe=int((mask&(companion<=.1)).sum()),
                    pairOK=int((mask&local).sum()),protected517=int((mask&priorOK[i]&priorOK[j]).sum()),
                    expanded=int((mask&fullOK[i]&fullOK[j]).sum()),rescalable=int((mask&feasible[i]&feasible[j]).sum()),
                    medianMin=float(np.median(strength[mask])),medianPartner=float(np.median(companion[mask])),
                    medianWorst=float(np.median(np.maximum(peak[i],peak[j])[mask])),
                    mean453=float(held.mean()),max453=float(held.max()),over453=int((held>.1).sum()),
                    meanExtra=float(outer.mean()),maxExtra=float(outer.max()),overExtra=int((outer>.1).sum()),
                    overNewFamilies=int((outer[:,outside]>.1).sum()),meanNewFamilies=float(outer[:,outside].mean()),
                    # Severity is pooled over 64 selectors. Only pair statistics depend on the mask.
                    single64=int(fullOK.sum()),singleScale64=int(feasible.sum()))
                summary.append(s)
                if tag=='ten':joint[key]=s['expanded']
            for u,v in zip(i,j):
                cases.append(dict(layer=l,method=mode,A=items[ids[u]]['taxon'],B=items[ids[v]]['taxon'],
                    stable=bool(ok[u]and ok[v]),minA=selfmin[u],minB=selfmin[v],aToB=inside[u,v],bToA=inside[v,u],
                    worstA=peak[u],worstB=peak[v],offA=items[who[top[u]]]['taxon'],offB=items[who[top[v]]]['taxon'],
                    passExpanded=bool(fullOK[u]and fullOK[v]),scalePossible=bool(feasible[u]and feasible[v])))
            log(key,it*3+r+1,6)
    archive20(A23,**data,extra=extra,newFamilies=outside,source=ids,held=lookup[te],development=lookup[tr],pairs=ij,stable=both)
    return dict(checks=checks,tenPass=joint,extra=len(extra),outsideFitFamilies=int(outside.sum()),
        newFamilies=len({items[j]['family']for j in np.array(extra)[outside]}),
        note='Severity and single64 columns are over all 64 probes, including under ten. The 1375 have four old prompts, not ten. Primary external screen 453, additional 1375, 163 used to constrain background. 64 old queries in fit only. No reloaded model or original intervention. Failure of rescaling is only for each fixed direction and all specified subjects, not all linear maps.'),cases,summary
if __name__=='__main__':
    stage23(A23,address23,'Minimal norm fit on old four prompts of 64 targets, add 652 constraints (163 other species x 4, exact zero) or matched count random unit rows. Bidirectional .5/.1 gate all 6 remaining prompts on 64 and 453. Expand by extra 1375 old queries x 4 and both old frames on 453; separately report families outside target and fit. No threshold refit. Positive rescaling feasible iff minimum target >=5*max absolute other for each frozen direction, nonzero max. Numerical tolerance 1e-7 on training.',[D23,R23],['p4523_risk.py'])

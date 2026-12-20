"""Direct late product decomposition. Fixed development means, no interventions."""
import p4524_base
from p4531_native import *
def anatomy31(q,log):
    from scipy.special import logsumexp
    need(raw31()==book(N31)['receipt'],'recovery')
    m=sites31();r,c=samples29();enroll=eligible31(m)
    files15(D17,['header.json','readout.npy','b20.npz','b33.npz'])
    header=read(D17/'header.json');need(header['vocab']==sum(q['design']['choices'],[]),'palette')
    W=np.load(D17/'readout.npy').astype(float)
    ix=np.stack([np.arange(6932,7588,4),np.arange(0,328,2),np.arange(6934,7588,4)],1)
    ix=np.stack([ix,ix+1],2)
    need(np.array_equal(m['ids'][ix],np.broadcast_to(np.arange(164)[:,None,None],ix.shape)),'order')
    gold=c['gold'][:164];V=c['obs'][:164,:,:,:11].astype(float);pos=c['top'][:164]
    H=B17(fetch30(m['origin'][ix.ravel()],40,3)).astype(float)
    rms=1/np.sqrt((H*H).mean(1)+header['eps'])
    token=H@W.T*rms[:,None]
    bounds=np.cumsum([0,*map(len,q['design']['choices'])])
    calc=np.stack([logsumexp(token[:,i:j],1)for i,j in zip(bounds,bounds[1:])],1)
    actual=V.reshape(-1,11);approx=float(abs(calc-actual).mean())
    need(approx<.20,'final readout error')
    pairs=np.array([(i,j)for i in range(164) for j in range(i+1,164)
        if (r[i]['family'],r[i]['genus'])==(r[j]['family'],r[j]['genus'])])
    i,j=pairs.T;size=len(i);need(size==262,'pairs')
    a=np.arange(984).reshape(164,6);p=a[i].ravel();t=a[j].ravel()
    diff,coef,beg=secant17(q,token,t,p)
    need(abs(np.add.reduceat((token[p]-token[t])*coef,beg,axis=1)-diff).max()<1.e-6,'pool')
    same=gold[i]==gold[j];test=~m['train'][i]
    need(np.array_equal(test,~m['train'][j]),'family')
    col=np.eye(11)[gold[i]]-np.eye(11)[gold[j]]
    v=np.eye(11)[gold[i[same]]];col[same]=v-(1-v)/10
    def contrast(x):return (x*col.repeat(6,axis=0)).sum(1).reshape(size,6)
    def apply(x):return contrast(np.add.reduceat(((x[p]-x[t])*coef),beg,axis=1))
    y=contrast(actual[p]-actual[t]);err=contrast(diff)-y
    log('readout',1,6);rows=[];cases=[];pan=dict(pairs=pairs,actual=y,roundFinal=err)
    for l in GATES31:
        D=np.load(D17/f'b{l}.npz')['down'].astype(float)
        gate=B17(arr31(f'b{l}_gate')[ix.ravel()]).astype(float)
        up=B17(arr31(f'b{l}_up')[ix.ravel()]).astype(float)
        z=B17(arr31(f'b{l}_z')[ix.ravel()]).astype(float)
        g=gate/(1+np.exp(-gate));del gate
        ref=np.flatnonzero(np.isin(ix.ravel(),enroll));need(len(ref)==356,'center')
        u0=up[ref].mean(0);g0=g[ref].mean(0)
        scale=(rms[p]+rms[t])*.5
        def direct(X):
            z=X@D.T
            return contrast(np.add.reduceat((z[p]-z[t])*scale[:,None]*coef,beg,axis=1))
        Y=direct(z);U=direct((up-u0)*g0);G=direct((g-g0)*u0)
        cross=direct((g-g0)*(up-u0));rounding=direct(z-g*up);linear=G+U
        need(abs(Y-linear-cross-rounding).max()<1e-8,'terms')
        for name,array in dict(z=Y,linear=linear,gate=G,up=U,cross=cross,rem=rounding).items():
            pan[name+str(l)]=array
        log('B'+str(l),l//10,6)
        for b,(aa,bb)in enumerate(pairs):
            for k in range(6):
                cases.append(dict(layer=l,code=r[aa]['code'],other=r[bb]['code'],same=bool(same[b]),evaluation=bool(test[b]),
                   view=['current','historical','common'][k//2],order=k%2,actual=y[b,k],reconstructionError=err[b,k],
                   product=Y[b,k],gate=G[b,k],up=U[b,k],interaction=cross[b,k],rounding=rounding[b,k]))
        for pool,s in [('full',np.ones(size,bool)),('evaluation',test)]:
            for kind,idx in [('same',s&same),('different',s&~same)]:
                if not idx.any():continue
                f=[r[v]['family']for v in i[idx]];w=draw14(f);w=w/w.sum(1,keepdims=True)
                def energy(F):return w@(F[idx]**2).mean(1)
                def rel(A,B):return 1-energy(A-B)/energy(A)
                o=dict(layer=l,pool=pool,kind=kind,n=int(idx.sum()),families=len(set(f)),
                    bothSix=int((c['six'][i[idx]]&c['six'][j[idx]]).sum()),natural=float(y[idx].mean()),
                    direct=float(Y[idx].mean()),actualAbs=float(abs(y[idx]).mean()),directAbs=float(abs(Y[idx]).mean()),
                    crossAbs=float(abs(cross[idx]).mean()),roundingAbs=float(abs(rounding[idx]).mean()),
                    allSixPositive=int((y[idx]>1e-7).all(1).sum()),directAllPositive=int((Y[idx]>1e-7).all(1).sum()))
                ci21(o,'linearR',rel(Y,linear));ci21(o,'upR',rel(Y,U));ci21(o,'gateR',rel(Y,G))
                ci21(o,'outputR',rel(y,Y));ci21(o,'interactionGain',rel(y,Y)-rel(y,linear))
                rows.append(o)
        del z,up,g
    log('contrasts',5,6);archive20(A31,**pan);log('saved',6,6)
    return dict(readoutMAE=approx,pairedReadoutMAE=float(abs(err).mean()),colors=list(inv.HUES),
      limit='Within-genus pair contrasts on all three primary names, both orders. Natural grouped first-token scores are from P4529. Direct contribution uses mean inverse final RMS and softmax secant computed with unrounded h40 readout. It omits scale changes, all other writes and later compensation. It is not causal or predictive. Same-color contrasts compare shared color vs other ten, not correctness. Registered distribution of labels need not equal what the model knows.'),cases,rows
if __name__=='__main__':
    stage31(A31,anatomy31,'Exploratory. All 262 within-genus pairs registered first three names x two orders. Split native terminal B33 and B20 contribution into mean-gate times up difference, mean-up times gate difference, centered interaction and BF16 product rounding. Means on 356 development anchors. Project through original down and color token readout P4517. Require 1e-8 product sum, 1e-6 group integral, .20 mean absolute color-score reconstruction. Compare R versus zero on direct product and final margins, and interaction gain. Family bootstrap. No interpretation as interventions.',[M31,N31],['p4531_native.py','p4531_static.py','p4531_capture.py','p4517_account.py'])

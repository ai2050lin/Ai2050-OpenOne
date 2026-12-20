"""Change the external support, keep the actual question and all model data fixed."""
import p4524_base
from p4532_base import *
def rotation32(q,log):
    m=panel28(M32);s=panel28(S32);old=panel28(G31);r,_=samples29()
    b=old['condition_coeff'];u=m['indices'];Q=u.ravel();ids=np.arange(164)
    cases=[];rows=[];pan={};replay=0.;n=0
    for order in ('best','opposite'):
        X={}
        for k in CHOICE31['condition']:
            z=s[k][:,:,:,Q]
            X[k]=z.max(2) if order=='best'else np.where(np.arange(len(Q))%2,z[:,:,0],z[:,:,1])
        for mode in ('original','symmetric'):
            Y=[]
            for t in range(3):
                a,c=np.flatnonzero(np.arange(3)!=t)
                L=np.full((164,len(Q)),b[0],float)
                for j,k in enumerate(CHOICE31['condition']):
                    U,V=X[k][[a,c]]
                    w=b[1+4*j:5+4*j].copy()
                    if mode=='symmetric':w[:2]=w[:2].mean()
                    for g,x in zip(w,[U,V,np.maximum(U,V),U*V]):L+=g*x.astype(float)
                if t==1 and mode=='original' and order=='best':
                    replay=float(abs(L-old['condition'][:,Q]).max());need(replay<1e-8,'old')
                Y.append(L.reshape(164,3,164,2))
            Y=np.stack(Y)
            key=order+'_'+mode;pan[key]=Y
            for pool,(kid,_) in sides31(m).items():
                nids=len(kid);I=np.arange(nids)
                sub=Y[:,kid][:,:,:,kid]
                raw=1/(1+np.exp(-sub))
                comp=np.exp(sub)/(1+np.exp(sub).sum(1,keepdims=True))
                for op,H in [('solo',raw),('competitive',comp)]:
                    A=H.transpose(0,2,1,3,4)[:,:,I,I,:].min(-1)
                    cross=np.stack([A[k,k]for k in range(3)])
                    present=np.stack([A[np.arange(3)!=k,k].mean(0)for k in range(3)])
                    weakest=cross.argmin(0);uniq=np.diff(np.sort(cross,axis=0)[:2],axis=0)[0]>1e-7
                    follows=np.stack([A[k,k]+1e-7<A[k,np.arange(3)!=k].min(0)for k in range(3)])
                    family=draw14([r[i]['family']for i in kid]);family=family/family.sum(1,keepdims=True)
                    group=m['group'][kid]==1
                    for i,g in enumerate(kid):
                        for k,name in enumerate(ROLE32):
                            cases.append(dict(order=order,mode=mode,pool=pool,op=op,code=r[g]['code'],prior=int(m['group'][g]),
                              six=bool(m['six'][g]),query=name,out=cross[k,i],present=present[k,i],
                              weakest=bool(uniq[i]and weakest[i]==k),follows=bool(follows[k,i]),
                              holdCurrent=A[0,k,i],holdHistorical=A[1,k,i],holdCommon=A[2,k,i]))
                    for label,mask in [('all',np.ones(nids,bool)),('focus110',group)]:
                        for k,name in enumerate(ROLE32):
                            row=dict(order=order,mode=mode,pool=pool,op=op,subset=label,query=name,n=int(mask.sum()),
                              omittedWeak=int(follows[k,mask].sum()),everyOmittedWeak=int(follows[:,mask].all(0).sum()),
                              weakestFair=int(((weakest==k)&uniq&mask).sum()),tied=int((~uniq&mask).sum()),
                              outOn=int((cross[k,mask]>=.5).sum()),includedMean=float(present[k,mask].mean()),outMean=float(cross[k,mask].mean()))
                            w=family[:,mask];w=w[w.sum(1)>0];w=w/w.sum(1,keepdims=True)
                            ci21(row,'inclusion',w@(present[k,mask]-cross[k,mask]))
                            rows.append(row)
            n+=1;log(key,n,4)
    archive20(C32,**pan)
    return dict(replay=replay,limit='P4531 external score frozen. Self support is a confound probe only. Primary held name equivalence on three common registers, with both orders. No claims about within-model interventions or a blind test.'),cases,rows
if __name__=='__main__':
    stage32(C32,rotation32,SPEC32['motivation']+' On 984 primary queries keep P4531 original weights. Omit each name role across the gallery. In each gallery count the omitted role as weakest only when below both supplied names by >1e-7, then compare each role under its own omission. Controls reverse support order only vs best of 2, symmetrize A/C coefficients, independent vs competitive normalization. Report all, 110, and family isolation; one matched contrast per subject.',[M32,S32])

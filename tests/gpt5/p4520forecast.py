"""Post-audit supplement: decompose a fixed prediction's error reduction. No new inference."""
import numpy
import p4517_base
from p4520_suffix import *
from p4520_units_fixed import B20,DB20,Y20
FORECAST=BASE20/'forecast'
AUD='28b8d75f9721f3d9791904198902ac3c56f40f6a3b36f3fb1a2ca49f278f90e0'
def forecast(q,log):
    m,z,f,_,_,p,h,_,tr,te=setup18()
    V=np.load(F20/'local/panel.npz')['finalV'].astype(float)
    pr=np.load(D20/'projections.npz');raw=pr['raw'][:,:len(p)].astype(float);mid=pr['mid'][:,:len(p)].astype(float)
    scale=np.load(X20/'local/panel.npz')['inverses'][-1,:len(p),None]
    att=mid-raw[:-1];mlp=raw[1:]-mid
    parts=dict(embed=raw[0]*scale,attention=att.sum(0)*scale,otherMLP=(mlp.sum(0)-mlp[27])*scale,
       B27=mlp[27]*scale,rounding=V-raw[-1]*scale)
    full=list(parts)
    need(abs(sum(parts.values())-V).max()<1.e-7,'value closure')
    focus=np.load(Y20/'local/panel.npz')
    prod=np.load(DB20/'z.npy',mmap_mode='r')
    col=np.load(DB20/'connection.npz')['coeff'].astype(float)
    for key in ['focus','energy','static','random']:
        for n in [1,128]:
            sel=focus[key][:n]
            parts[key+str(n)]=(B17(prod[:len(p),sel]).astype(float)@col[sel])*scale
    tags=list(parts);Z=np.stack(list(parts.values()),1)
    score=zero16(z[f[:,:,[1,4]],:11].astype(float))
    control=readcsv16(L20,'pairs.csv')
    cases=[];rows=[]
    pairs,i,j=contrast20(m,te)
    groups=groups20(m,pairs);draw=draw14([g[0] for g,_ in groups])
    for a,source in enumerate(['science','common']):
        for t,target in enumerate(['science','common']):
            pred=[];pure=[]
            for d in [0,1]:
                k=h[:,a,d]
                x=V[k]-V[k[tr]].mean(0)
                norm=np.linalg.norm(x,axis=1)
                X=x/norm[:,None]
                P=(Z[k]-Z[k[tr]].mean(0))/norm[:,None,None]
                A=np.eye(128);b0=np.zeros((128,11));y=score[:,t,1-d]
                for g,idx in bygen17(m,tr):
                    U=X[idx]-X[idx].mean(0)
                    A+=U.T@U/len(idx);b0+=U.T@(y[idx]-y[idx].mean(0))/len(idx)
                B=np.linalg.solve(A,b0)
                pred.append(P[te]@B);pure.append(X[te]@B)
            Y=np.stack(pred,1);S=np.stack(pure,1)
            need(abs(Y[:,:,:len(full)].sum(2)-S).max()<1.e-8,'prediction closure')
            D=score[te,t,::-1];T=D[i]-D[j];P=S[i]-S[j];C=Y[i]-Y[j]
            den=np.square(T).mean((1,2));err=np.square(T-P).mean((1,2))
            gain=((2*T-P)[:,:,None]*C).mean((1,3))
            loss=(np.square((T-P)[:,:,None]+C).mean((1,3))-err[:,None])
            agg=np.array([np.column_stack([den,err,gain,loss])[idx].mean(0) for _,idx in groups])
            total=draw@agg
            R=1-total[:,1]/total[:,0]
            share=total[:,2:2+len(tags)]/total[:,0,None]
            omit=total[:,2+len(tags):]/total[:,0,None]
            expected=next(v for v in control if v['method']=='finalV' and v['source']==source and v['target']==target and v['scope']=='all')
            need(abs(float(expected['R'])-R[0])<1.e-10 and abs(share[:,:len(full)].sum(1)-R).max()<1.e-8,'R identity')
            for k,tag in enumerate(tags):
                row=dict(source=source,target=target,part=tag,additive=tag in full,R=R[0])
                for key,x in [('gain',share[:,k]),('omit',omit[:,k]),('vsStatic',share[:,k]-share[:,tags.index('static128')]),('vsEnergy',share[:,k]-share[:,tags.index('energy128')])]:
                    row[key],row[key+'Lo'],row[key+'Hi']=ci17(x)
                rows.append(row)
            for (g,idx),data in zip(groups,agg):
                cases.append(dict(source=source,target=target,family=g[0],genus=g[1],pairs=len(idx),den=data[0],error=data[1],**dict(zip(tags,data[2:2+len(tags)]))))
            log(source+target,2*a+t+1,4)
    return dict(basis=AUD,additive=full,interpretation='Signed split of an external prediction at fixed observed RMS and feature norms. Partial groups overlap B27. No knockout, no native output effect, no proof of storage.'),cases,rows
if __name__=='__main__':
    need(file_sha(BASE20/'audit.json')==AUD,'main')
    stage20(FORECAST,forecast,dict(common=SPEC20,basis=AUD,posthoc='Follow up after main audit. Reuse fixed terminal V ridge and 2110 same-genus contrasts. Split each aligned predicted difference by observed final scales across raw residual writes. Allocate gain p_j dot (2t-p) / t^2 symmetrically, equally across genera, normalized by total target energy. Omission is only subtraction from a probe prediction. Compare frozen discovery top 128 B27 against static, energy and random sets in both naming systems. Require both same-name lower bounds above static and energy before prioritizing for causal study. No tuning or new blind claim.'),[L20,Y20,G20,X20,B20,F20],['p4520_color.py','p4520_mapping_fixed.py','p4520_features.py','p4520_account.py','p4520_suffix.py','p4520_units_fixed.py'])

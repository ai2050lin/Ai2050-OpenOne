"""Fixed contrast at existing answer-state boundaries; this is not an intervention."""
import p4524_base
from p4534_contrast import *
import p4514_color as readout34
L34=R34/'readout'
def lens34(q,log):
    m=panel28(M34);e=panel28(E34);v=panel28(A34)
    raw=e['Y'];orig=e['D']
    lens,shard=readout34.native_weights(q)
    ix=sites31()['origin'][m['U'].ravel()]
    material=readcsv16(M34);pan={};rows=[];cases=[]
    scopes=['primary','strong','same']
    for h,t in enumerate([40,28,34]):
        H=B17(fetch30(ix,t,3));Z=lens(H).reshape(*raw.shape).astype(float)
        del H
        if t==40:
            gold=e['obs'][...,:11]
            def unique(A):
                return np.where(A.max(3)>np.partition(A,-2,axis=3)[...,-2],A.argmax(3),-1)
            agreement=float((unique(Z)==unique(gold)).mean())
            diff=float(abs(gold-Z).max())
            need(agreement>=.995 and diff<=.15,'final readout fidelity')
        x,D=axes34(m,Z);C=x.mean(3)
        pan['Z'+str(t)]=Z;pan['D'+str(t)]=D;pan['center'+str(t)]=C
        for scope in scopes:
            mask=m['scope_'+scope];idx,W=weight34(m,mask)
            def total(a):return W@agg34(a.mean(1),idx)
            for name,Q,U in [('difference',D,orig),('center',C,v['center'])]:
                A=Q[mask,0];B=Q[mask,1];a=U[mask,0];b=U[mask,1]
                row=dict(layer=t,scope=scope,term=name,n=len(A))
                def energy(x,y):return total(x*y)/np.sqrt(total(x*x)*total(y*y))
                for k,y in [('cross',energy(A,B)),('taxonFinal',energy(A,a)),('aliasFinal',energy(B,b)),
                            ('taxonFinalRatio',np.sqrt(total(A*A)/total(a*a))),('aliasFinalRatio',np.sqrt(total(B*B)/total(b*b)))]:
                    ci21(row,k,y)
                rows.append(row)
        for j in np.flatnonzero(m['scope_primary']&v['two']):
            cases.append(dict(left=material[j]['left'],right=material[j]['right'],layer=t,
               minD=D[j].min(),minSeparated=(D[j]/2-abs(C[j])).min()))
        log(str(t),h+1,3)
    archive20(L34,**pan)
    return dict(shard=shard,maxError=diff,agreement=agreement,limit='Original final norm + palette vocabulary rows read on cached hs28 and hs34 only; hs40 calibration. No optimization on the 39. Alignment with own eventual D or pair average differs from cross-name agreement. No causal site inferred.'),cases,rows
if __name__=='__main__':
    stage34(L34,lens34,'Post hoc equal-genus logit lens at fixed hs28/34 terminal sites. Compare individual signed pair difference vs common offset across names and to own final outputs. Final readout must reproduce stored scores under P4526 tolerances (<=.15 and >=.995).',[M34,E34,A34,S34],['p4534_contrast.py','p4534_behavior.py','p4534_prediction.py','p4534_features.py','p4514_color.py'])

"""Separate target vs competition. Reversing a fixed-rival decomposition mechanically changes the switch term."""
import p4524_base
from p4529_base import *
Z29=R29/'competition'
def symmetric29(q,log):
    r,m=samples29();f=panel28(G29);rows=[];cases=[];arrays={}
    groups=groups29(m)
    def test(k):return np.array([v[k]=='True'for v in r])
    groups.update(noCommon=groups['primary']&~test('anyCommon'),noHistory=groups['primary']&test('disjoint'),strong=groups['primary']&test('strong'))
    for h,key in enumerate(('reference','candidate')):
        for d in range(2):
            S=f[key+'_target'][d].reshape(8,-1);G=f[key+'_gap'][d].reshape(8,-1);B=f[key+'_blocks'][d]
            rivals=f[key+'_rival'][d].reshape(8,-1)
            # a = change in gap vs initial opponent, b = change vs final opponent.
            i=np.arange(4);j=i+4
            a=B[j,i]-B[i,i];b=B[j,j]-B[i,j];mean=(a+b)/2
            dt=S[j]-S[i];dy=G[j]-G[i];dr=dt-dy
            lo=dy-a.sum(-1);hi=dy-b.sum(-1)
            A=mean.sum(-1);K=(lo+hi)/2
            need(lo.max()<1e-9 and hi.min()>-1e-9 and abs(A+K-dy).max()<1e-9,'both directions')
            if d:need(abs(dr).max()<1.e-9,'constant rival')
            y=dict(gap=dy,target=dt,competition=dr,first=lo,last=hi,symmetric=K,lex=mean[:,:,0],hidden=mean[:,:,1:].sum(-1),
                 absTarget=abs(dt),absTop=abs(dr),lostOld=(G[i]>1e-7)&(G[j]<=1.e-7),swap=rivals[i]!=rivals[j])
            arrays[key+str(d)]=np.concatenate([mean,dt[...,None],dr[...,None],lo[...,None],hi[...,None]],-1)
            for k,v in enumerate(r):
                cases.append(dict(method=key,direction=d,index=k,code=v['code'],alias=v['historical'],**{s:float(x[:,k].mean())for s,x in y.items()}))
            for pop,t in groups.items():
                w=weights29(r,t)
                row=dict(method=key,direction=d,scope=pop,**report29(r,t))
                for label,x in y.items():ci21(row,label,w@x[:,t].mean(0))
                for j,s in enumerate(LABEL28[1:],1):row[s]=float(mean[:,t,j].mean())
                rows.append(row)
            log(key,2*h+d+1,4)
    archive20(Z29,**arrays)
    return dict(limit='Post hoc directional sensitivity; means over both orders. Competition is change in max competitor score, not number of competitors. Symmetric attribution uses both endpoint rivals, still external arithmetic. Columns: six symmetric components then target and max competitor changes then first, last residuals.'),cases,rows
if __name__=='__main__':
    stage29(Z29,symmetric29,'Post hoc after observing high forward switching. Compare direct decomposition into the target and strongest rival score shifts and midpoint of two fixed-rival decompositions. Compute both nonpositive and nonnegative switch residuals. No causal framing.',[M29,G29,D29])

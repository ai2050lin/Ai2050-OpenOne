"""Control the apparent stability of the common component for a global hue tendency."""
import p4524_base
from p4534_readout import *
J34=R34/'shared'
def shared34(q,log):
    m=panel28(M34);K=panel28(L34);v=panel28(E34);tr=m['eligible'];g=m['gen']
    loc=m['pair'][:,0];mask=m['scope_primary']
    count=np.unique(g,return_inverse=True,return_counts=True)
    idx,nums=count[1:];many=nums[idx[loc]]>=4
    cases=[];rows=[];pan={}
    for h,t in enumerate(['28','34','observed']):
        V=v['Y'] if t=='observed'else K['Z'+t]
        means=V[tr].mean(0)
        sums=np.zeros((len(nums),2,2,11));np.add.at(sums,idx,V)
        for tag,on in [('primary',mask),('neighbors',mask&many)]:
            a,b=m['pair'][on].T;color=m['c'][on];d=m['d'][on];ii=np.arange(len(a))
            def axis(X):return X[ii,:,:,color]-X[ii,:,:,d]
            delta=axis(V[a]-V[b]);C=axis((V[a]+V[b])*.5)
            common=axis(np.broadcast_to(means,(len(a),)+means.shape))
            centered=C-common
            Z,W=weight34(m,on)
            def avg(A):return W@agg34(A.mean(1),Z)
            def cosine(X):
                x,y=X[:,0],X[:,1]
                return avg(x*y)/np.sqrt(avg(x*x)*avg(y*y))
            row=dict(layer=t,scope=tag,n=len(a),genera=len(W[0]))
            for key,X in [('center',C),('centerMinusDev',centered),('diff',delta)]:
                ci21(row,key,cosine(X))
            ci21(row,'gap',cosine(centered)-cosine(delta));rows.append(row)
            if tag=='neighbors':
                neighbors=axis((sums[idx[a]]-V[a]-V[b])/(nums[idx[a]]-2)[:,None,None,None])
                pan[t]=np.stack([C,common,neighbors,delta])
                # Compare all three forecasts for each target role on identical pairs.
                for target in (0,1):
                    source=1-target
                    Y=C[:,target];M=common[:,target]
                    base=avg(abs(Y-M))
                    pair=avg(abs(Y-(M+centered[:,source])))
                    donor=avg(abs(Y-(M+neighbors[:,source]-common[:,source])))
                    info=dict(layer=t,held=target,n=len(a),genera=len(W[0]))
                    for key,val in [('base',base),('own',pair),('donor',donor),('ownAdvantage',donor-pair)]:ci21(info,key,val)
                    cases.append(info)
        log(t,h+1,3)
    archive20(J34,**pan)
    return dict(limit='Descriptive. The same two color axes are used at all layers. A pair center contains global group preference and within-genus effects. A development mean is not a controlled causal subtraction. Other specimens are additional inputs. No score or threshold changed.'),cases,rows
if __name__=='__main__':stage34(J34,shared34,'Post hoc. Raw cross-name center vs subtracting the development mean per view and order. Separately for genera with >=4 species compare forecasting target center via other-name pair or all other same-genus visible specimens, after restoring the same dev prior. No optimization.',[L34,E34,M34],['p4534_readout.py','p4534_contrast.py','p4534_behavior.py','p4534_prediction.py','p4534_features.py'])

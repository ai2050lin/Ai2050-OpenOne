"""Report calibration, signs, and which member loses the two-color contest."""
import p4524_base
from p4534_behavior import *
def weight34(m,valid):
    i=m['pair'][valid,0]
    g,one,idx=np.unique(m['gen'][i],return_index=True,return_inverse=True)
    fam=m['family'][i[one]]
    W=draw14(fam);W/=W.sum(1,keepdims=True)
    return idx,W
def agg34(a,idx):
    v=np.zeros((idx.max()+1,)+a.shape[1:],float)
    np.add.at(v,idx,a)
    return v/np.bincount(idx).reshape((-1,)+(1,)*(a.ndim-1))
def signs34(a,b):
    return (a*b>0)&(abs(a)>EPS34)&(abs(b)>EPS34)
def performance34(ax,raw,res,x,D,T):
    s=signs34(res,T).all(2);w=signs34(ax,x).all((2,3))
    d=signs34(raw,D).all(2)
    return dict(err=abs(res-T).mean(2),rawErr=abs(raw-D).mean(2),sign=s,rawSign=d,who=w,joint=s&w,
         swapped=signs34(-res,T).all(2),trueOrder=(raw>EPS34).all(2))
def metrics34(q,log):
    m=panel28(M34);e=panel28(E34);f=panel28(F34);x=e['x'];D=e['D'];T=e['T']
    rows=[];cases=[];pan={};summary={};comparisons=[]
    scopes=['primary','strong','strict','shared','same','all']
    W={a:weight34(m,m['scope_'+a])for a in scopes}
    models=book(F34)['methods']+['sameNameOtherOrder','swappedCarry']
    for h,name in enumerate(models):
        if name=='sameNameOtherOrder':
            ax=x[:,:,::-1];raw=D[:,:,::-1];res=T[:,:,::-1]
        elif name=='swappedCarry':
            ax=x[:,::-1,:,::-1];raw=-D[:,::-1];res=-T[:,::-1]
        else:
            pred=f[name]
            ax,raw=axes34(m,pred[:,:,0]);_,res=axes34(m,pred[:,:,1])
        A=performance34(ax,raw,res,x,D,T);keys=list(A)
        arrays=np.stack(list(A.values()),2)
        pan[name]=np.stack([raw,res,ax[...,0],ax[...,1]])
        for scope in scopes:
            mask=m['scope_'+scope];idx,w=W[scope];G=agg34(arrays[mask],idx)
            summary[name,scope]=G
            for t,role in enumerate(['taxon','alias']):
                score=G[:,t].mean(0)
                z=A['joint'][mask,t]
                rows.append(dict(method=name,scope=scope,held=role,n=len(idx),genera=len(G),jointCount=int(z.sum()),
                    **dict(zip(keys,score.tolist()))))
        log(name,h+1,len(models))
    for scope in scopes:
        w=W[scope][1];base=summary['pooled',scope]
        for target in ['constant','letters','embed','carry','output','h12','h20','last28','last34','heads','z33','sameNameOtherOrder']:
            ref=summary[target,scope]
            for t,role in enumerate(['taxon','alias']):
                a=w@base[:,t];b=w@ref[:,t]
                row=dict(scope=scope,held=role,baseline=target)
                for j,k in enumerate(keys[:6]):
                    dv=1-a[:,j]/np.maximum(b[:,j],1.e-12) if k in ('err','rawErr')else a[:,j]-b[:,j]
                    ci21(row,k,dv)
                cases.append(row)
    archive20(S34,**pan)
    return dict(methods=models,metrics=keys,limit='Held name is the one being forecast, using both orders of its other name. Raw who uses the two color signs of both objects in BOTH orders, not first-token efficacy. Joint = who and correct residual sign on both orders. MAE gain is fractional, rates are absolute differences. Same-color order diagnostic only, same-name reversed is privileged.'),cases,rows
if __name__=='__main__':stage34(S34,metrics34,SPEC34['test']+' Compare joint sign+who. Raw sign and MAE separately. Same-name reversed needs held view.',[M34,F34,E34],['p4534_behavior.py','p4534_prediction.py','p4534_features.py'])

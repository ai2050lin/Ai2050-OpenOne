"""Exploratory post-forecast subtraction of common response and within-pair comparison."""
from p4673_metrics import *


def compute(tag):
    z,pred=load(tag)
    score=center(z["natural"])
    results={}
    for j,label in enumerate(factors):
        item={}
        cols=[2*j,2*j+1]
        a=score[:,[0,1<<j]]
        y=a[:,::-1]-a
        def subtract(x):
            return x-x.mean(0)
        def pair(x):
            cube=x.reshape(24,2,2,2,11)
            return cube[:,0]-cube[:,1]
        for key in ["c1","c2","c4","c3","c5","c6","c7","f1","f2","f3"]:
            observed=center(z[key][:,cols])-a
            item[key]=dict(residual=R(subtract(observed-y),subtract(y)),
                           contrast=R(pair(observed-y),pair(y)))
        item["common"]=energy(y.mean(0))/energy(y)
        item["relativeQ"]=interval((subtract(center(z["c2"][:,cols])-a-y))**2-
                                     (subtract(center(z["f2"][:,cols])-a-y))**2)
        results[label]=item
    outercols=[0,2,3,4,5]
    winner=z["natural"][:,[0,2,4,8,16]].argmax(2)
    qualified=(winner==outer[:,None]).reshape(24,2,2,5).all(axis=(1,2))
    vals={}
    for key in ("true","wrong","zero"):
        changes=z[key][:,outercols]-z["natural"][:,[0,2,4,8,16]]
        err=changes[np.arange(11)!=np.broadcast_to(outer[:,None,None],changes.shape)].reshape(96,5,10).std(2)
        vals[key]=err.reshape(24,2,2,5)
    d=vals["wrong"]-vals["true"]
    rev=(d>0).all(axis=1)
    out=dict(n=int(qualified.sum()),count=int((rev&qualified[:,None]).sum()),
             gap=float(d.transpose(0,3,1,2)[qualified].mean()) if qualified.any() else None)
    results["qualified"]=out
    signed=[]
    for f in range(0,32,2):
        x=score[:,f+1]-score[:,f]
        select=lambda lab:x[np.arange(96),lab]
        signed.append(select(inner)-select(outer))
    groupdiff=np.stack(signed,1).reshape(24,4,16)
    mask=(inner!=outer).reshape(24,4,1)
    denom=(mask.sum(1)*16).flatten()
    numerator=groupdiff.sum((1,2))
    bootstrap=counts@numerator/(counts@denom)
    results["semanticMargin"]=[float(numerator.sum()/denom.sum()),*np.quantile(bootstrap,[.0125,.9875]).tolist()]
    write(B/(tag+"_relative.json"),results)
    return results,rev,qualified


if __name__=="__main__":
    joint=[]
    overlap=[]
    for tag in models:
        result,r,q=compute(tag)
        print(tag,result["focus"],result["qualified"],result["semanticMargin"])
        joint.append(r)
        overlap.append(q)
    both=joint[0]&joint[1]
    passed=overlap[0]&overlap[1]
    summary=dict(reversals=int(both.sum()),qualified=int(passed.sum()),qualifiedRev=int((both&passed[:,None]).sum()))
    print(summary)
    write(B/"common.json",summary)


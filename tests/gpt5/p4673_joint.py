"""Factorial causal contrasts and reciprocal cross-language replacement."""
from p4673_metrics import *


def replay(doc):
    z=doc["natural"]
    a=center(z[:,[i for i,j,k in edges]])
    b=center(z[:,[j for i,j,k in edges]])
    out={}
    for j,label in enumerate(factors):
        loc=slice(2*j,2*j+2)
        delta=(b-a)[:,loc]
        y={key:center(val[:,loc])-a[:,loc] for key,val in doc.items() if key.startswith(("c","f","restore"))}
        h,s,q=[y["c"+str(bit)] for bit in [1,2,4]]
        den=float((delta**2).sum())
        def projection(v):
            return float(np.sum(v*delta)/den)
        def relative(v):
            return float(np.sum(v**2)/den)**.5
        out[label]=dict(rms=energy(delta)**.5,
            recovery={k:R(v-delta,delta) for k,v in y.items()},
            signed={k:projection(v) for k,v in y.items()},
            coupling=relative(y["c7"]-h-s-q),
            freeInteraction=relative(y["f3"]-y["f1"]-y["f2"]),
            QxH=relative(y["c5"]-h-q),QxS=relative(y["c6"]-s-q),
            clampQError=relative(y["f3"]-y["c3"]),
            geometry=relative(y["restore"]-y["c7"]))
    return out


def names(doc):
    z=doc["natural"][:,frames]
    ans=labels[:,frames]
    err={}
    ref=z.argmax(2)
    for k in ["true","wrong","zero"]:
        d=doc[k]-z
        err[k]=d[np.arange(11)!=ans[...,None]].reshape(num,6,10).std(axis=2)
    gap=err["wrong"]-err["true"]
    hit=ref==ans
    hurt=hit&(doc["zero"].argmax(2)!=ans)
    close=np.diff(np.sort(z,axis=2)[:,:,-2:],axis=2)[:,:,0]<=1
    result={}
    for label,cols in [("outer",[0,2,3,4,5]),("inner",[1]),("default",[0])]:
        d=gap[:,cols].reshape(pairs,2,2,-1)
        results={}
        for key in ("true","wrong"):
            ok=doc[key].argmax(2)==ans
            results[key]=dict(rescue=int((ok&hurt)[:,cols].sum()),
                              harm=int((~ok&hit)[:,cols].sum()),
                              closeRescue=int((ok&hurt&close)[:,cols].sum()))
        result[label]=dict(n=int(hit[:,cols].size),correct=int(hit[:,cols].sum()),damaged=int(hurt[:,cols].sum()),
                           closeDamage=int((hurt&close)[:,cols].sum()),positive=int((d>0).sum()),
                           reciprocal=int((d>0).all(1).sum()),gap=interval(d),
                           vsZero=interval((err["zero"]-err["true"])[:,cols]),
                           costs={k:float(x[:,cols].mean()) for k,x in err.items()},outcome=results)
    # For each transplanted V compare free Q and opposite-focus Q, keeping all other arms fixed.
    result["Qcross"]={}
    for key in ("true","wrong","zero"):
        delta=center(doc["q"+key]-doc[key][:,:2])
        result["Qcross"][key]=energy(delta)**.5
    result["Qcross"]["interaction"]=energy(center(doc["qtrue"]-doc["true"][:,:2]-doc["qwrong"]+doc["wrong"][:,:2]))**.5
    return result,err


def score(tag):
    doc,pred=load(tag)
    z=doc["natural"]
    m=margin(z[:,:32],labels)
    projected=margin(pred["h8_joint"],labels)
    data=dict(behavior=effects(z),prediction=predictions(z,pred),replay=replay(doc))
    data["donor"],errors=names(doc)
    obs=[]
    vobs=[]
    for i in range(num):
        name=panel[i//2]["names"][i%2]
        for k in range(32):
            obs.append(dict(name=name,frame=k,gold=colors[labels[i,k]],response=colors[z[i,k].argmax()],
                            margin=m[i,k],predicted=projected[i,k],guess=colors[pred["h8_joint"][i,k].argmax()]))
        for k,f in enumerate(frames):
            vobs.append(dict(name=name,frame=f,own=panel[i//2]["names"][1-i%2],
                             other=panel[i//2^1]["names"][1-i%2],gold=colors[labels[i,f]],
                             response=colors[z[i,f].argmax()],**{key+"Err":v[i,k] for key,v in errors.items()},
                             **{key:colors[doc[key][i,k].argmax()] for key in errors}))
    save(tag+"_cases.csv",obs)
    save(tag+"_values.csv",vobs)
    write(B/(tag+"_results.json"),data)
    print(tag,data["donor"])
    print(data["prediction"]["h8_joint"])
    for k,r in data["replay"].items():
        print(k,[(key,round(r["recovery"][key],3)) for key in ["c1","c2","c4","c3","c5","c6","c7","f1","f2","f3"]])


if __name__=="__main__":
    for tag in sys.argv[1:]:
        score(tag)


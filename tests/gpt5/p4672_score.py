"""Locked outcomes, qualification and paired diagnostics. No training on evaluation scores."""
from p4672_panel import B, read, write, models, np, colors, sha, old, csv
from functools import lru_cache

panel=read(B/"panel.json")
triples=read(B/"triples.json")
indices=np.arange(len(triples))
target=np.array([r["target"] for r in triples])
other=np.array([r["other_id"] for r in triples])
subject=np.array([r["i"] for r in triples])
group=np.array([r["group"] for r in triples])
domain=np.array([r["domain"] for r in triples])
gold=np.array([r["gold"] for r in triples])
rival=np.array([r["rival"] for r in triples])
arms=["zero","random","own","other","avgOwn","avgOther","stepOwn","stepOther"]


def load(tag):
    folder=B/tag[0]
    for name,digest in read(folder/"done.json").items():
        assert sha(folder/name)==digest
    assert sha(folder/"forecast.npz")==read(folder/"prediction.json")["sha"]
    assert read(folder/"plan.json")["seal"]==sha(B/"seal.json")
    return dict(np.load(folder/"effects.npz")),dict(np.load(folder/"forecast.npz")),read(B/(tag+".json"))


@lru_cache(None)
def weights(n):
    return np.random.default_rng(4672).multinomial(n,np.ones(n)/n,size=20000)/n


def stat(x,g):
    unique,inv=np.unique(g,return_inverse=True)
    if not len(unique):
        return [0,None,None,None]
    m=np.bincount(inv,x)/np.bincount(inv)
    lo,hi=np.quantile(weights(len(m))@m,[.0125,.9875])
    return [len(m),float(m.mean()),float(lo),float(hi)]


def save(name,rows):
    with (B/name).open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def margin(z,labels):
    best_alt=np.where(np.arange(11)==labels[:,None],-np.inf,z).max(1)
    return z[np.arange(len(labels)),labels]-best_alt


def errors(z,ref,remove):
    delta=z-ref
    if remove is not None:
        delta=delta[np.arange(11)!=remove[:,None]].reshape(len(ref),10)
    return delta.std(axis=1)


def forecast_metrics(actual,forecast,rows,tag):
    use=np.array([panel[r["i"]]["domain"]=="new" for r in rows])
    groups=np.array([panel[r["i"]]["family"] for r in rows])[use]
    labels=np.array([panel[r["i"]]["gold"] for r in rows])[use]
    z=actual[use]
    m=margin(z,labels)
    first,second=np.argsort(z,axis=1)[:,[-1,-2]].T
    ix=np.arange(len(z))
    near=z[ix,first]-z[ix,second]<=1
    means={}
    scores={}
    details=[dict(name=panel[r["i"]]["names"][r["j"]],frame=r["f"],family=grp,
                  gold=colors[y],winner=colors[a],runner=colors[b],margin=float(d))
             for r,grp,y,a,b,d in zip([r for r in rows if use_row(r)],groups,labels,first,second,m)]
    for key,p in forecast.items():
        y=p[use]
        pm=margin(y,labels)
        scores[key]=(pm-m)**2
        means[key]=dict(mse=float(scores[key].mean()),sign=float(((pm>0)==(m>0)).mean()),
                        winner=float((y.argmax(1)==first).mean()),pair=float((y[ix,first]>y[ix,second]).mean()),
                        nearPair=float((y[ix,first]>y[ix,second])[near].mean()),near=int(near.sum()))
        for row,guess,w in zip(details,pm,y.argmax(1)):
            row[key]=float(guess)
            row[key+"Color"]=colors[w]
    for key,data in means.items():
        data["advantage8"]=stat(scores[key]-scores["name8"],groups)
        data["R"]=1-data["mse"]/means["mean"]["mse"]
    save(tag+"_prediction.csv",details)
    return means


def use_row(r):
    return panel[r["i"]]["domain"]=="new"


def eligible(z,rows):
    passed=np.ones(len(panel),dtype=bool)
    for r,a in zip(rows,z):
        passed[r["i"]]&=panel[r["i"]]["gold"]==a.argmax()
    return passed


def token_set(r):
    return set(r["ids"][r["start"]:r["start"]+r["n"]])


def summarize(tag,doc,rows,qualified):
    ref=doc["natural"][target]
    win=ref.argmax(1)
    natural=win==gold
    proximity=np.sort(ref,axis=1)
    near=proximity[:,-1]-proximity[:,-2]<=1
    miss=natural&(doc["zero"].argmax(1)!=gold)
    costs={k:errors(doc[k],ref,gold) for k in arms}
    no_winner={k:errors(doc[k],ref,win) for k in ("own","other")}
    gap=costs["other"]-costs["own"]
    equal=np.array([r["equal"] for r in triples])
    disjoint=np.array([all(not(token_set(rows[r["target"]])&token_set(rows[r[k]])) for k in ("own","other")) for r in triples])
    alias=np.array([r["target"]!=r["own"] for r in triples])
    both=qualified[subject]&qualified[other]
    matched=np.array([r["domain"]=="new_same" for r in triples])
    detail=[]
    for k,r in enumerate(triples):
        detail.append(dict(**{key:value for key,value in r.items() if key not in arms},passed=int(both[k]),noOverlap=int(disjoint[k]),label=colors[gold[k]],
                           natural=colors[win[k]],boundary=int(near[k]),hurt=int(miss[k]),D=float(gap[k]),
                           **{a:float(costs[a][k]) for a in arms},
                           **{a+"Color":colors[doc[a][k].argmax()] for a in arms}))
    save(tag+"_arms.csv",detail)
    subsets={key:domain==key for key in np.unique(domain)}
    subsets.update(qualified=matched&both,equal=matched&equal,disjoint=matched&disjoint,
                   plantAlias=(domain=="plant")&alias,plantReplay=(domain=="plant")&~alias,
                   sameNear=matched&near)
    for f in [0,1]:
        subsets["frame"+str(f)]=matched&np.array([r["f"]==f for r in triples])
    out={}
    for label,mask in subsets.items():
        def stats(x):
            return stat(x[mask],group[mask])
        def count(v):
            return int((mask&v).sum())
        outcome={}
        for k in arms:
            right=doc[k].argmax(1)==gold
            outcome[k]=[count(miss&right),count(natural&~right),count(right)]
        out[label]=dict(n=int(mask.sum()),groups=len(set(group[mask])),correct=count(natural),
                        damage=count(miss),wins=count(gap>0),delta=stats(gap),
                        randomGap=stats(costs["random"]-costs["own"]),zeroGap=stats(costs["zero"]-costs["own"]),
                        averageGap=stats(costs["avgOther"]-costs["avgOwn"]),
                        stepGap=stats(costs["stepOther"]-costs["stepOwn"]),
                        omitWinner=stats(no_winner["other"]-no_winner["own"]),
                        costs={k:stats(a)[1] for k,a in costs.items()},outcome=outcome,
                        marginGap=stats(margin(doc["own"],gold)-margin(doc["other"],gold)))
        if label.startswith("plant") or label.endswith("different"):
            def lead(v):
                return v[indices,gold]-v[indices,rival]
            out[label].update(drop=stats(lead(ref)-lead(doc["other"])),rivalWins=count(doc["other"].argmax(1)==rival))
    return out,gap


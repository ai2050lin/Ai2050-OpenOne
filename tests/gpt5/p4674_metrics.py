"""Confirmatory paired measures, without using evaluation outputs for fitting."""
from p4674_panel import *

old.verify(B/"seal.json")
items=read(B/"panel.json")["test"]
names=[name for item in items for name in item["names"]]
labels=np.repeat([[r["outer"],r["inner"]] for r in items],2,axis=0)
y=np.tile(labels,(1,2))
idx=np.arange(len(names))
alt=np.arange(4)^1
weights=np.random.default_rng(4674).multinomial(40,np.ones(40)/40,size=20000)/40


def centered(x):
    return x-x.mean(-1,keepdims=True)


def remove_common(x):
    return (x-x.reshape(80,2,4,11).mean(0)[idx%2])


def clusters(x):
    return np.asarray(x).reshape(40,-1).mean(1)


def interval(x,den=None,minus=False):
    a=clusters(x)
    b=clusters(den) if den is not None else np.ones(40)
    value=a.mean()/b.mean()
    samples=weights@a/(weights@b)
    if minus:
        value=1-value
        samples=1-samples
    return [float(value),*np.quantile(samples,[.0125,.9875]).tolist()]


def loaded(tag):
    path=B/tag[0]
    for folder in [path,B/(tag[0]+"t")]:
        for f,h in read(folder/"done.json").items():
            assert sha(folder/f)==h
    assert sha(path/"forecast.npz")==read(path/"prediction.json")["sha"]
    return {k:centered(v.astype(float)) for k,v in np.load(path/"data.npz").items()}


def recovery(effect,goal):
    err=effect-goal
    return interval(err**2,goal**2,True)


def margin(x):
    mask=np.arange(11)==y[:,:,None]
    return x[mask].reshape(y.shape)-np.where(mask,-np.inf,x).max(-1)


def interaction(x):
    return remove_common(x-x.mean(1,keepdims=True))


def compare_forecast(tag,d):
    pred={k:centered(v[:,2:].astype(float)) for k,v in np.load(B/tag[0]/"forecast.npz").items()}
    z=d["natural"]
    change=z[:,alt]-z
    truth=d["delta_free"]-z
    def loss(x):
        return (margin(x)-margin(z))**2
    out={}
    for key,v in pred.items():
        if key.endswith("_effect") or key=="causal_mean":
            out[key]=dict(R=recovery(v,truth),relative=recovery(remove_common(v),remove_common(truth)),
                          gain=interval((truth-pred["causal_mean"])**2-(truth-v)**2))
            continue
        out[key]=dict(boundary=interval(loss(v),loss(pred["mean"]),True),
                      mse=float(loss(v).mean()),win=float((v.argmax(2)==z.argmax(2)).mean()),
                      vsAdd=interval(loss(pred["h8_add"])-loss(v)),
                      interact=recovery(interaction(v),interaction(z)),
                      change=recovery(v[:,alt]-v,change),
                      nonfood=float(1-loss(v)[104:128].mean()/loss(pred["mean"])[104:128].mean()))
    return out


def causal(tag,full,eligible):
    d={k:v[:,2:] for k,v in full.items()}
    rows=read(B/f"{tag}_test.json")[::6]
    length=np.array([r["end"]-r["start"] for r in rows])
    equal=length==length[idx^2]
    z=d["natural"]
    goal=z[:,alt]-z
    winner=z.argmax(2)
    stable=((winner==y)&(winner[:,alt]==y[:,alt])&(y!=y[:,alt]))
    common=goal-remove_common(goal)
    result=dict(common=interval(common**2,goal**2),n_equal=int(equal.sum()),qualified=int(eligible.sum()),
                accuracy=float((winner==y).mean()),stable=int(stable.sum()),
                qualified_stable=int((stable&eligible[:,None]).sum()),arms={},advantage={},donor={})
    for mode in ["free","hold"]:
        for prefix,donor in [("",idx^2),("far_",(idx+80)%160),("alias_",idx^1)]:
            same=d[prefix+"same_"+mode]
            both=d[prefix+"both_"+mode]
            delta=d[prefix+"delta_"+mode]
            donor_change=z[donor]-z
            diff=winner[donor]!=winner
            on=winner[donor, :][:,alt]!=winner[:,alt]
            result["donor"][prefix+mode]=dict(
                projection=interval((same-z)*donor_change,donor_change**2),
                disagreement=int(diff.sum()),follow=int(((same.argmax(2)==winner[donor])&diff).sum()),
                retain=int(((same.argmax(2)==winner)&diff).sum()),
                conflict=int(on.sum()),delta_recipient=int(((delta.argmax(2)==winner[:,alt])&on).sum()),
                both_recipient=int(((both.argmax(2)==winner[:,alt])&on).sum()))
            result["advantage"][prefix+mode]=interval((both-z[:,alt])**2-(delta-z[:,alt])**2)
            arms={"same":same,"both":both,"delta":delta,"difference":z+both-same}
            if not prefix:
                arms["switch"]=d["switch_"+mode]
            for arm,x in arms.items():
                err=x-z[:,alt]
                ok=x.argmax(2)==y[:,alt]
                score=dict(R=recovery(x-z,goal),relative=recovery(remove_common(x-z),remove_common(goal)),
                           equal=float(1-(err[equal]**2).mean()/(goal[equal]**2).mean()),
                           eligible=float(1-(err[eligible]**2).mean()/(goal[eligible]**2).mean()),
                           nonfood=float(1-(err[104:128]**2).mean()/(goal[104:128]**2).mean()),
                           stable_hits=int((stable&ok).sum()),eligible_hits=int((stable&ok&eligible[:,None]).sum()),
                           form=[float(1-(err[:,j:j+2]**2).mean()/(goal[:,j:j+2]**2).mean()) for j in [0,2]])
                result["arms"][prefix+arm+"_"+mode]=score
    result["prediction"]=compare_forecast(tag,d)
    return result


def main():
    full={tag:loaded(tag) for tag in models}
    valid=labels[:,0]!=labels[:,1]
    eligible=valid.copy()
    for tag,d in full.items():
        good=(d["natural"][:,:2].argmax(2)==labels).all(1)
        eligible &= good
        print(tag,"qualified",int((good&valid).sum()),"of",int(valid.sum()))
    print("both",int(eligible.sum()))
    for tag,d in full.items():
        metrics=causal(tag,d,eligible)
        write(B/f"{tag}_results.json",metrics)
        with (B/f"{tag}_cases.csv").open("w",encoding="utf-8-sig",newline="") as fp:
            cols=["natural","switch_hold","switch_free","same_free","both_free","delta_free","delta_hold","far_delta_free","alias_delta_free"]
            writer=csv.writer(fp)
            writer.writerow(["group","receiver","donor","qualified","frame","outside","inside",*cols])
            for i,name in enumerate(names):
                for f in range(3):
                    writer.writerow([i//4,name,names[i^2],eligible[i],f,*[colors[j] for j in labels[i]],
                        *["/".join(colors[j] for j in d[k][i,2*f:2*f+2].argmax(1)) for k in cols]])


if __name__=="__main__":
    main()

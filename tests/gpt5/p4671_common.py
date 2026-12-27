"""Post hoc same-triplet audit. No new interventions."""
from p4671_metrics import *
from p4671_relations import fit
def data(tag):
    with (B/f"{tag}_matched.csv").open(encoding="utf-8-sig")as f:
        return {(r["target"],r["own"],r["other"]):r for r in csv.DictReader(f)}
q,g=map(data,models)
keylist=sorted(set(q)&set(g),key=lambda k:int(k[0]))
rows=read(B/"qwen_trial.json")
other=read(B/"glm_trial.json")
assert all(a["text"]==b["text"] for a,b in zip(rows,other,strict=True))
ids=np.array(keylist,int)
ix=ids[:,0]
a,b=ids[:,1:].T
families=np.array([panel[rows[i]["i"]]["family"]for i in ix])
folds=np.array([sorted(set(families)).index(f)%5 for f in families])
used=set()
distinct=np.zeros(len(ix),bool)
for j,(t,u,v) in enumerate(ids):
    pair={rows[t]["i"], rows[v]["i"]}
    if pair&used:continue
    used.update(pair)
    distinct[j]=True
results={"n":len(ids),"distinct":int(distinct.sum()),"families":len(set(families))}
one=[]
for tag,table in zip(models,(q,g)):
    delta=np.array([float(table[k]["restB"])-float(table[k]["restA"])for k in keylist])
    assert all(panel[rows[u]["i"]]["family"]==panel[rows[v]["i"]]["family"] for u,v in zip(ix,b))
    slopes={}
    for dep in [0,4,8,14,20,28]:
        h=np.load(B/tag[0]/f"h{dep}.npy")[:,0]
        h=unit(h)
        gap=(h[ix]*(h[a]-h[b])).sum(1)
        # Fixed scalar linear regression, folds separate entire families. Test magnitude versus training mean.
        pred=np.zeros_like(delta)
        base=np.zeros_like(delta)
        for f in np.unique(folds):
            train=folds!=f
            test=~train
            base[test]=delta[train].mean()
            u=gap-gap[train].mean()
            pred[test]=base[test]+u[test]*(u[train]@delta[train])/max(1e-10,u[train]@u[train])
        slopes[dep]=dict(corr=float(np.corrcoef(delta,gap)[0,1]),R=float(1-np.sum((pred-delta)**2)/np.sum((base-delta)**2)))
    results[tag]=dict(wins=int((delta>0).sum()),uniqueWins=int((delta[distinct]>0).sum()),
                      stats=grouped(delta,families),unique=grouped(delta[distinct],families[distinct]),fit=slopes)
    one.append(delta)
results["bothWin"]=int((np.min(one,axis=0)>0).sum())
results["bothUnique"]=int((np.min(one,axis=0)[distinct]>0).sum())
results["crossCorr"]=float(np.corrcoef(*one)[0,1])
write(B/"common.json",results)
print(results)
with (B/"common.csv").open("w",encoding="utf-8-sig",newline="")as f:
    out=csv.writer(f)
    out.writerow(["target","own","other","name","alias","control","disjointSubset","qwenGap","glmGap"])
    for i,key in enumerate(keylist):
        out.writerow([*key,*[q[key][x]for x in ("name","alias","control")],int(distinct[i]),one[0][i],one[1][i]])


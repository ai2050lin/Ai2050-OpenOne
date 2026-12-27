"""Cross-name donor and positional edge diagnostics. Repeated queries are nested in families."""
from p4671_pick import *
from p4671_base import done, sha
import p4671_pick as pick

def centered(x):
    return x-x.mean(-1,keepdims=True)
def norm(x):
    return np.sqrt(np.mean(x*x,axis=-1))
def unit(x):
    return x/np.maximum(1e-10,np.linalg.norm(x,axis=-1,keepdims=True))
def mean(x):
    return float(np.mean(x))if len(x) else None
def grouped(x,groups):
    if not len(x):return None
    keys=sorted(set(groups))
    values=np.array([np.mean(x[groups==key])for key in keys])
    boot=np.random.default_rng(4671).choice(values,(10000,len(keys))).mean(1)
    return [len(keys),float(values.mean()),*np.quantile(boot,[.00625,.99375]).tolist()]

def audit_alias(tag,rows,doc,eligible):
    donors=read(B/(tag+"_donors.json"))
    target,own,wrong=np.array(donors["arms"]).T
    meta={(r["i"],r["j"]):r for r in donors["matched"]}
    controls=[meta[rows[k]["i"],rows[k]["j"]]for k in target]
    frame=np.array([rows[k]["kind"]for k in target])
    origin=np.array([rows[k]["i"]for k in target])
    families=np.array([panel[i]["family"]for i in origin])
    other=np.array([v["other"] for v in controls])
    daily=np.array([panel[i]["domain"]=="object" for i in origin])
    same=np.array([v["within"]for v in controls])
    both=np.array([v["both"]for v in controls])
    gold=np.array([panel[i]["gold"]for i in origin])
    groups={}
    ref=doc["natural"][target]
    for title,dm in [("object",daily),("flower",~daily)]:
        for f in (0,1):
            for label,flags in [("pool",dm),("within",dm&same),("strict",dm&both),
                                ("withinStrict",dm&same&both),("correct",dm&both&eligible[target])]:
                mask=(frame==f)&flags
                if not mask.any():continue
                res=dict(n=int(mask.sum()),objects=len(set(origin[mask])),donors=len(set(other[mask])),
                         within=int(same[mask].sum()),natural=int((ref[mask].argmax(-1)==gold[mask]).sum()))
                for k in ["8","20"]:
                    variants=doc["donor"+k]
                    broken=doc["access"+k][6,target]
                    err=norm(centered(variants-ref))
                    a,b,c,d=err
                    loss=norm(centered(broken-ref))
                    g=families[mask]
                    def interval(z):return grouped(z[mask],g)
                    correct=ref.argmax(-1)==gold
                    damaged=mask&correct&(broken.argmax(-1)!=gold)
                    diff=variants.argmax(-1)==gold
                    res[k]=dict(error=[mean(x[mask])for x in [loss,a,b,c,d]],gap=interval(b-a),
                                overBlock=interval(loss-a),K=interval((b-c+d-a)/2),
                                V=interval((b-d+c-a)/2),interaction=interval(a+b-c-d),
                                damaged=int(damaged.sum()),rescued=diff[:,damaged].sum(1).tolist(),
                                harmed=(~diff[:,mask&correct&(broken.argmax(-1)==gold)]).sum(1).tolist())
                groups[f"{title}{f}_{label}"]=res
    # True and control azimuths, sharing the same receiver at each boundary.
    for k in [0,4,8,14,20,28]:
        x=np.load(B/tag[0]/f"h{k}.npy")
        for name,res in groups.items():
            f=int(name.split("_")[0][-1])
            dm=daily if name.startswith("object")else ~daily
            mask=(frame==f)&dm
            grid=x[[i for i,r in enumerate(rows)if r["kind"]==f and r["i"]<len(panel)
                    and panel[r["i"]]["domain"]==name.split("_")[0][:-1]]]
            suffix=name.split("_")[1]
            if suffix in ("within","withinStrict"):mask&=same
            if suffix in ("strict","withinStrict","correct"):mask&=both
            if suffix=="correct":mask&=eligible[target]
            assert mask.sum()==res["n"]
            mu=grid.mean(0)
            delta=(unit(x[target[mask]]-mu)*(unit(x[own[mask]]-mu)-unit(x[wrong[mask]]-mu))).sum(-1)
            res.setdefault("cos",{})[str(k)]=delta.mean(0).tolist()
    return groups

def selection(rows,lookup,doc):
    q=read(B/"qualification.json")["results"]
    winner=doc["natural"].argmax(-1)
    sets={}
    for domain in ["flower","object"]:
        for tier in ["stable","strict"]:
            for kind in ["first","any","both"]:
                subset=[]
                for i,r in enumerate(panel):
                    if r["domain"]!=domain:continue
                    a=[all(q[t][i][tier][j]for t in models)for j in range(len(r["names"]))]
                    if not any(a) or (kind=="first"and not a[0]) or (kind=="both"and not(len(a)==2 and all(a))):continue
                    if (i,0,0) in lookup:subset.append((i,[0,1]if kind=="both"else [a.index(True)]))
                sets[domain+"_"+tier+"_"+kind]={i:[bool(all(winner[lookup[i,j,f]]==panel[i]["gold"] for j in names))
                                                     for f in [0,1]]for i,names in subset}
    return sets


def predictions(path,doc,rows):
    frozen=read(path/"prediction.json")
    assert frozen["digest"]==sha(path/"forecast.npz")
    scores=np.load(path/"forecast.npz")
    ids=scores["ids"]
    targets=np.array([panel[rows[k]["i"]]["gold"] for k in ids])
    res={}
    for domain in ("flower","object"):
        mask=scores["fold_"+domain]>=0
        y=centered(doc["natural"][ids][mask])
        mu=scores["mean"][mask]
        base=((y-mu)**2).sum()
        res[domain]={"n":len(y),"actual":mean(y.argmax(-1)==targets[mask])}
        for k in scores.files:
            if k.startswith("fold") or k=="ids":continue
            pred=scores[k][mask]
            res[domain][k]=dict(reduction=float(1-((y-pred)**2).sum()/base),
                                top=mean(pred.argmax(-1)==y.argmax(-1)),label=mean(pred.argmax(-1)==targets[mask]))
    return res

def effects(rows,doc,lookup,eligible):
    q=read(B/"qualification.json")["results"]
    answer=doc["natural"].argmax(-1)
    out={}
    for title in ["object","flower"]:
        for level in ["stable","strict"]:
            for count in [1,2]:
                for f in (0,1):
                    chosen=[]
                    for k,r in enumerate(rows):
                        i,j=r["i"],r["j"]
                        if i>=len(panel)or panel[i]["domain"]!=title or r["kind"]!=f:continue
                        if count==2 and len(panel[i]["names"])!=2:continue
                        if count==1 and j!=0:continue
                        if not all(all(q[tag][i][level][:count])for tag in models):continue
                        chosen.append(k)
                    if not chosen:continue
                    ix=np.array(chosen)
                    truth=np.array([panel[rows[i]["i"]]["gold"]for i in chosen])
                    ref=doc["natural"][ix]
                    good=answer[ix]==truth
                    row=dict(n=len(ix),correct=int(good.sum()),evidence=int(eligible[ix].sum()))
                    for dep in ("8","20"):
                        a=doc["access"+dep][:,ix]
                        diff=norm(centered(a-ref))
                        valid=a.argmax(-1)==truth
                        lost=good&~valid[0]
                        damaged=good&~valid[6]
                        row[dep]=dict(rms=diff.mean(1).tolist(),win=valid.sum(1).tolist(),
                            harmed=(good&~valid).sum(1).tolist(),saved=(lost&valid).sum(1).tolist(),
                            evidenceHarm=(eligible[ix]&~valid).sum(1).tolist(),
                            nameLoss=int(damaged.sum()), interaction=float(norm(centered(a[7]-a[6]-a[1]+a[0])).mean()))
                    out[f"{title}_{level}_{count}_{f}"]=row
    return out


def compare_pairs(lookup,doc,sets,path):
    results=[]
    frozen=np.load(path/"forecast.npz")
    qmap={int(k):j for j,k in enumerate(frozen["ids"])}
    for p in read(B/"pairs.json"):
        if not p["first"] and p["unit"]=="family":continue
        i,j,h,l=(p[k]for k in ["i","j","h","l"])
        a,b=panel[i]["gold"],panel[h]["gold"]
        ids=[lookup[i,j,0],lookup[h,l,0]]
        def contrast(x):
            return float(x[0,a]-x[0,b]-x[1,a]+x[1,b])
        rec=dict(p)
        view=sets[p["domain"]+"_"+p["level"]+"_"+p["form"]]
        rec["pass"]=all(view[i]+view[h])
        rec["simple"]=view[i][0] and view[h][0]
        rec["focus"]=view[i][1] and view[h][1]
        rec["base"]=contrast(doc["natural"][ids])
        for k in ["mean0","mean4","mean8","lex","query8"]:
            rec[k]=contrast(frozen[k][[qmap[u]for u in ids]])
        fs=[lookup[i,j,1],lookup[h,l,1]]
        rec["focusMargin"]=contrast(doc["natural"][fs])
        if p["domain"]=="flower":
            ls=[lookup[i,j,2],lookup[h,l,2]]
            for dep in ["8","20"]:
                x=doc["access"+dep]
                rec["interaction"+dep]=[contrast(v[fs]-v[ls])for v in x]
        results.append(rec)
    return results

def run(tag):
    path=done(tag[0])
    doc=dict(np.load(path/"effects.npz"))
    rows=read(B/(tag+"_trial.json"))
    lookup={(r["i"],r["j"],r["kind"]):k for k,r in enumerate(rows)}
    winner=doc["natural"].argmax(-1)
    eligible=np.zeros(len(rows),bool)
    for k,r in enumerate(rows):
        if r["i"]>=len(panel):continue
        item=panel[r["i"]]
        null=lookup[len(panel)+int(item["domain"]=="object"),0,r["kind"]]
        eligible[k]=winner[k]==item["gold"] and winner[null]!=item["gold"]
    sets=selection(rows,lookup,doc)
    out=dict(sets=sets,forecast=predictions(path,doc,rows),access=effects(rows,doc,lookup,eligible),
             pairs=compare_pairs(lookup,doc,sets,path),alias=audit_alias(tag,rows,doc,eligible))
    write(B/(tag+"_results.json"),out)
    print(tag,out["forecast"])
    print(out["alias"].get("object1_strict"))
    print(out["access"]["object_strict_2_1"])

if __name__=="__main__":
    for tag in sys.argv[1:]:run(tag)


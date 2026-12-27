"""Diagnostic held-family fit of the observed response using only states through hs8."""
from p4671_metrics import *
import os
def fit(x,y,group):
    prediction=np.zeros_like(y)
    base=np.zeros_like(y)
    for fold in sorted(set(group)):
        test=group==fold
        train=~test
        mean_y=y[train].mean(0)
        base[test]=mean_y
        z=unit(x-x[train].mean(0))
        a=z[train]
        prediction[test]=mean_y+z[test]@a.T@np.linalg.solve(a@a.T+np.eye(len(a)),y[train]-mean_y)
    return dict(R=float(1-((y-prediction)**2).sum()/((y-base)**2).sum()),
                cosine=mean((unit(y-base)*unit(prediction-base)).sum(1))),prediction

def relation(tag):
    path=done(tag[0])
    doc=np.load(path/"effects.npz")
    rows=read(B/(tag+"_trial.json"))
    lookup={(r["i"],r["j"],r["kind"]):k for k,r in enumerate(rows)}
    report={}
    # Within-category comparison uses a common class and color but different objects;
    # only rows of one name type, no overlapping name tokens, no outcome selection.
    groups=[]
    for j in (0,1):
        ids=[r["i"]for r in rows if r["i"]<len(panel) and r["kind"]==1 and r["j"]==j and panel[r["i"]]["domain"]=="object"]
        tokens={i:tuple(v for g,v in zip(rows[lookup[i,j,1]]["roles"],rows[lookup[i,j,1]]["ids"])if g==1)for i in ids}
        for i in ids:
            matches=defaultdict(list)
            for h in ids:
                if i==h or panel[i]["gold"]!=panel[h]["gold"] or len(tokens[i])!=len(tokens[h]) or set(tokens[i])&set(tokens[h]):continue
                matches[panel[i]["family"]==panel[h]["family"]].append(lookup[h,j,1])
            if matches[True]and matches[False]:
                groups.append((lookup[i,j,1],matches[True],matches[False],panel[i]["family"],j))
    print(tag,len(groups),flush=True)
    reuse={}
    for dep in [0,4,8,14,20,28]:
        h=np.load(path/f"h{dep}.npy")
        result=[]
        for j in (0,1):
            indices=[k for k,r in enumerate(rows)if r["i"]<len(panel)and r["kind"]==1 and r["j"]==j and panel[r["i"]]["domain"]=="object"]
            pool=h[indices]
            z=unit(pool-pool.mean(0))
            table={k:m for m,k in enumerate(indices)}
            sim=np.stack([a@a.T for a in z.transpose(1,0,2)],-1)
            diff=[];families=[]
            for k,a,b,f,v in groups:
                if j!=v:continue
                x=sim[table[k]]
                diff.append(x[[table[h]for h in a]].mean(0)-x[[table[h]for h in b]].mean(0))
                families.append(f)
            result.append(dict(n=len(diff),gap=[grouped(d,np.array(families))for d in np.array(diff).T]))
        reuse[dep]=result
        del h
    report["reuse"]=reuse
    for domain in ("flower","object"):
        main=[k for k,r in enumerate(rows) if r["kind"]==1 and r["i"]<len(panel) and panel[r["i"]]["domain"]==domain]
        ids=[rows[k]["i"]for k in main]
        cmp=[lookup[r["i"],r["j"],2 if domain=="flower" else 0]for r in (rows[k] for k in main)]
        families=[panel[i]["family"] for i in ids]
        fold=np.array([sorted(set(families)).index(f)%5 for f in families])
        access=doc["access8"]
        y=centered(doc["natural"][main]-doc["natural"][cmp])
        effect=centered(access[7,main]-access[6,main])
        effects=[y,effect]
        table={}
        chars=np.zeros((len(ids),4096),np.float32)
        for u,k in enumerate(main):
            label="^"+panel[ids[u]]["names"][rows[k]["j"]].lower()+"$"
            chars[u,[(ord(a)*131+ord(b))%4096 for a,b in zip(label,label[1:])]]=1
        preds={}
        for dep in [0,4,8]:
            h=np.load(path/f"h{dep}.npy",mmap_mode="r")
            views={"name"+str(dep):h[main,0],"end"+str(dep):h[main,1]}
            if dep==0:views["lex"]=chars
            else:views["question"+str(dep)]=h[main,3]-h[cmp,3]
            for name,x in views.items():
                table[name]=[]
                for a,response in enumerate(effects):
                    stats,pred=fit(x,response,fold)
                    table[name].append(stats)
                    preds[name+str(a)]=pred
        report[domain]=table
        np.savez(B/f"{tag}_{domain}_fit.npz",rows=np.array(main),fold=fold,**preds)
    write(B/f"{tag}_geometry.json",report)
    print(report["flower"],report["object"],flush=True)
if __name__=="__main__":
    for tag in sys.argv[1:]:relation(tag)


"""Cross-model intersection, matched rows, and a second check of K/V effects."""
from p4671_metrics import *
both=[read(B/f"{t}_results.json")for t in models]
q,g=both
for name in q["sets"]:
    sets=[z["sets"][name]for z in both]
    print(name,len(sets[0]),*[sum(all(v)for v in a.values()) for a in sets],
          sum(all(sets[0][k]+sets[1][k])for k in sets[0]))
table=[]
for i,r in enumerate(panel):
    if i not in set(read(B/"chosen.json")):continue
    study={}
    for level in ["strict","stable"]:
        for tier in ["first","any","both"]:
            field=r["domain"]+"_"+level+"_"+tier
            if str(i) in q["sets"][field]:
                study[level+"_"+tier]=int(all(q["sets"][field][str(i)]+g["sets"][field][str(i)]))
    table.append(dict(index=i,domain=r["domain"],group=r["family"],genus=r["genus"],name=r["names"][0],
                      alias=" | ".join(r["names"][1:]),gold=colors[r["gold"]],**study))
def save_csv(path,table):
    with path.open("w",encoding="utf-8-sig",newline="")as f:
        out=csv.DictWriter(f,list(dict.fromkeys(k for r in table for k in r)))
        out.writeheader()
        out.writerows(table)
save_csv(B/"confirmed.csv",table)
pairs=[]
for a,b in zip(q["pairs"],g["pairs"],strict=True):
    assert [a[k]for k in ("i","j","h","l")]==[b[k]for k in ("i","j","h","l")]
    pairs.append({k:a[k]for k in ("domain","unit","group","level","form","same","first","i","j","h","l")}|
                 dict(left=panel[a["i"]]["names"][a["j"]],right=panel[a["h"]]["names"][a["l"]],
                      jointPass=int(a["pass"]and b["pass"]),jointSimple=int(a["simple"] and b["simple"]),
                      jointFocus=int(a["focus"]and b["focus"]),qwen=int(a["pass"]),glm=int(b["pass"])))
save_csv(B/"comparison.csv",pairs)
for d in ("flower","object"):
    for level,form in [("stable","first"),("stable","any"),("strict","both")]:
        pool=[v for v in pairs if not v["same"] and v["domain"]==d and v["unit"]=="genus" and v["level"]==level and v["form"]==form]
        print(d,level,form,len(pool),sum(v["jointSimple"]for v in pool),sum(v["jointFocus"]for v in pool),
              [(v["left"],v["right"]) for v in pool if v["jointPass"]])
for tag in models:
    path=done(tag[0])
    views=read(B/f"{tag}_trial.json")
    effects=np.load(path/"effects.npz")
    assert np.max(abs(effects["access8"][7]-effects["natural"]))<.005
    simple=[k for k,v in enumerate(views) if v["kind"]==0]
    for k in ("8","20"):
        access=effects["access"+k]
        assert np.max(abs(access[5,simple]-access[7,simple]))<.005
        for v in read(B/f"{tag}_results.json")["alias"].values():
            x=v[k]
            assert abs(x["K"][1]+x["V"][1]-x["gap"][1])<1e-5
    details=[]
    for i,r in enumerate(views):
        if r["i"]>=len(panel):continue
        t=panel[r["i"]]
        item=dict(row=i,index=r["i"],name=t["names"][r["j"]],kind=r["kind"],gold=colors[t["gold"]]if r["kind"]!=2 else "",
                  natural=colors[effects["natural"][i].argmax()])
        for depth in ("8","20"):
            for j,y in enumerate(effects["access"+depth][:,i]):item[depth+"_"+str(j)]=colors[y.argmax()]
        details.append(item)
    save_csv(B/f"{tag}_trials.csv",details)
    print(tag,read(path/"audit.json"))


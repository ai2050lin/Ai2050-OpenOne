"""Run the prespecified comparisons on both completed devices one model at a time."""
from p4672_score import *
old.verify(B/"seal.json")
data={tag:load(tag) for tag in models}
eligible_by_model={k:eligible(z["natural"],rows) for k,(z,p,rows) in data.items()}
qualified=eligible_by_model["qwen"]&eligible_by_model["glm"]
summary={}
by_model={}
for tag,(doc,pred,rows) in data.items():
    result,gap=summarize(tag,doc,rows,qualified)
    by_model[tag]=gap
    null=[colors[z.argmax()] for z,r in zip(doc["natural"],rows) if panel[r["i"]]["domain"]=="null"]
    summary[tag]=dict(forecast=forecast_metrics(doc["natural"],pred,rows,tag),arms=result,null=null)
    print(tag,null)
    for key,item in result.items():
        print(key,item["n"],np.round(item["delta"],3) if item["n"] else [],item["damage"],item["outcome"]["own"],item["outcome"]["other"])
    for key,item in summary[tag]["forecast"].items():
        print(key,round(item["R"],3),round(item["winner"],3),np.round(item["advantage8"],3))
    print(result["new_same"])
    print(result["plant"]["drop"],result["plant"]["rivalWins"])
mask=domain=="new_same"
groups=[]
for family in sorted(set(group[mask])):
    take=mask&(group==family)
    groups.append(dict(family=family,n=int(take.sum()),**{k:float(x[take].mean()) for k,x in by_model.items()}))
save("themes.csv",groups)
summary["joint"]=dict(both=int(((by_model["qwen"]>0)&(by_model["glm"]>0)&mask).sum()),
                      themes=sum(g["qwen"]>0 and g["glm"]>0 for g in groups))
selection=[]
for i,item in enumerate(panel):
    if item["domain"]!="new":
        continue
    row=dict(name=item["names"][0],alias=item["names"][1],theme=item["family"],label=colors[item["gold"]],both=int(qualified[i]))
    for tag,(doc,_,rows) in data.items():
        hits=[colors[z.argmax()] for z,r in zip(doc["natural"],rows) if r["i"]==i]
        row[tag]=" ".join(hits)
        row[tag+"Pass"]=int(eligible_by_model[tag][i])
    selection.append(row)
save("new.csv",selection)
for k in ["both","qwenPass","glmPass"]:
    summary["joint"][k+"Qualified"]=sum(x[k] for x in selection)
print(summary["joint"])
write(B/"results.json",summary)


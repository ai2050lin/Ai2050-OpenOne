"""Exploratory paired comparisons beyond primary transfer tests."""
from p4672_score import *
import json


def clean(r,rows):
    return all(not(token_set(rows[r["target"]])&token_set(rows[r[key]])) for key in ("own","other"))


data={k:load(k) for k in models}
same=indices[domain=="new_same"]
diff=indices[domain=="new_different"]
assert np.array_equal(target[same],target[diff])
control=other[same]
names=subject[same]
groups=group[same]
joint=np.array([all(clean(triples[i],rows) for _,_,rows in data.values()) and triples[i]["equal"] for i in same])
keep=set()
used=set()
for i,j in zip(names,control):
    if i not in used and j not in used:
        used.update([i,j])
        keep.add((i,j))
exclusive=np.array([(i,j) in keep for i,j in zip(names,control)])
print("distinct",len(keep),"joint",joint.sum())
detail=[]
summary={}
for tag,(doc,forecast,rows) in data.items():
    ref=doc["natural"][target]
    costs={k:errors(doc[k],ref,gold) for k in arms}
    right=ref.argmax(1)==gold
    mask=right&(doc["zero"].argmax(1)!=gold)
    changes=costs["other"][same]-costs["own"][same]
    trans=costs["other"][diff]-costs["other"][same]
    saved=mask*((doc["own"].argmax(1)==gold).astype(int)-(doc["other"].argmax(1)==gold).astype(int))
    score=dict(extraRescue=stat(saved[same],groups),diffVsSame=stat(trans,groups),
               exclusive=stat(changes[exclusive],groups[exclusive]),equalNoOverlap=stat(changes[joint],groups[joint]),
               flipped=[int((saved[same]==k).sum()) for k in [1,-1]])
    for i in np.unique(target[same]):
        a=same[target[same]==i][0]
        b=diff[target[diff]==i][0]
        assert (doc["own"][a]==doc["own"][b]).all()
        r=triples[a]
        detail.append(dict(model=tag,theme=r["group"],frame=r["f"],name=r["name"],alias=r["alias"],control=r["control"],
            different=triples[b]["control"],label=colors[gold[a]],orig=colors[ref[a].argmax()],
            margin=float(margin(ref[a:a+1],gold[a:a+1])[0]),
            pred=float(margin(forecast["name8"][i:i+1],gold[a:a+1])[0]),
            **{k:colors[doc[k][a].argmax()] for k in ["zero","random","own","other"]},
            diff=colors[doc["other"][b].argmax()],trueErr=float(costs["own"][a]),
            sameErr=float(costs["other"][a]),diffErr=float(costs["other"][b])))
    for dep in [0,4,8,14,20,28]:
        x=np.load(B/tag[0]/f"h{dep}.npy").astype(float)
        cols=[]
        for col in [0,2]:
            vectors=x[:,col]
            val=np.empty(len(same))
            for f in [0,1]:
                selected=np.array([triples[i]["f"]==f for i in same])
                keys=same[selected]
                vectors0=vectors-vectors[target[keys]].mean(0)
                vectors0/=np.maximum(1e-12,np.linalg.norm(vectors0,axis=1,keepdims=True))
                true=[triples[k]["own"] for k in keys]
                wrong=[triples[k]["other"] for k in keys]
                val[selected]=(vectors0[target[keys]]*(vectors0[true]-vectors0[wrong])).sum(1)
            cols.append(stat(val,groups)[1])
        score[str(dep)]=cols
    summary[tag]=score
    print(tag,score)
save("cases.csv",detail)
write(B/"extra.json",summary)


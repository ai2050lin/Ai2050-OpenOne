"""Post-hoc receiver reversals in existing mutually matched two-by-two trials."""
from p4672_score import *

index={(r["i"],r["other_id"],r["j"],r["f"]):i for i,r in enumerate(triples) if r["domain"]=="new_same"}
pairs=[]
for (i,h,j,f),a in index.items():
    b=index.get((h,i,j,f))
    if i<h and b is not None:
        pairs.append((a,b))
left,right=np.array(pairs).T
save_rows=[dict(item1=triples[a]["name"],item2=triples[b]["name"],alias1=triples[a]["alias"],
                alias2=triples[b]["alias"],family=group[a],frame=triples[a]["f"],label=colors[gold[a]])
           for a,b in pairs]
allgood=np.ones(len(pairs),dtype=bool)
complete=np.ones(len(pairs),dtype=bool)
out={}
assert (gold[left]==gold[right]).all()
for tag in models:
    doc,pred,rows=load(tag)
    ref=doc["natural"][target]
    e1=errors(doc["own"],ref,gold)
    e2=errors(doc["other"],ref,gold)
    d=e2-e1
    dangle=[]
    def direction(z):
        omit=z[np.arange(11)!=gold[:,None]].reshape(-1,10)
        ctr=omit-omit.mean(1,keepdims=True)
        return ctr/np.linalg.norm(ctr,axis=1,keepdims=True).clip(1e-9)
    angle=(direction(ref)*(direction(doc["own"])-direction(doc["other"]))).sum(1)
    ok=(d[left]>0)&(d[right]>0)
    allgood&=ok
    inputs=np.stack([target[left],target[right],[triples[a]["own"] for a in left],[triples[b]["own"] for b in right]])
    correct=(doc["natural"][inputs].argmax(-1)==gold[left]).all(0)
    complete&=correct
    pairscore=(d[left]+d[right])/2
    out[tag]=dict(both=int(ok.sum()),mean=stat(pairscore,group[left]),
                  direction=stat((angle[left]+angle[right])/2,group[left]),
                  angleBoth=int(((angle[left]>0)&(angle[right]>0)).sum()),
                  allCorrect=int(correct.sum()),among=int((correct&ok).sum()))
    for k,row in enumerate(save_rows):
        row.update({tag+"D1":float(d[left[k]]),tag+"D2":float(d[right[k]]),tag+"AllCorrect":int(correct[k])})
out["common"]=dict(rows=len(pairs),both=int(allgood.sum()),allCorrect=int(complete.sum()),
                   bothAmongCorrect=int((complete&allgood).sum()),pairs=len(set(zip(subject[left],subject[right]))))
save("reversals.csv",save_rows)
write(B/"reversals.json",out)
print(out)


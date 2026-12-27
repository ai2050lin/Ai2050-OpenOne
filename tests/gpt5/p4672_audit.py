"""Recompute the main ten-score outcome via pairwise differences in float64."""
from p4672_score import *
from itertools import combinations

old.verify(B/"seal.json")
report=read(B/"results.json")
res={}
for tag in models:
    doc,pred,rows=load(tag)
    assert sha(B/tag[0]/"forecast.npz")==read(B/tag[0]/"prediction.json")["sha"]
    assert (B/tag[0]/"prediction.json").stat().st_mtime < (B/tag[0]/"effects.npz").stat().st_mtime
    loc=np.flatnonzero(domain=="new_same")
    ids=target[loc]
    assert len(set(ids))==len(ids)==616
    for i in loc:
        r=triples[i]
        a,b,c=[rows[r[key]] for key in ("target","own","other")]
        assert a["i"]==b["i"]!=c["i"] and a["j"]!=b["j"]==c["j"]
        assert a["f"]==b["f"]==c["f"]
        assert panel[a["i"]]["family"]==panel[c["i"]]["family"]
        assert panel[a["i"]]["gold"]==panel[c["i"]]["gold"]
    assert np.max(abs(doc["natural"][target]-doc["replay"]))<.005
    diff=[]
    for k in ["other","own"]:
        d=doc[k][loc].astype("float64")-doc["natural"][ids]
        e=np.zeros(len(ids))
        for a,b in combinations(range(11),2):
            e+=((d[:,a]-d[:,b])**2)*((gold[loc]!=a)&(gold[loc]!=b))
        diff.append(np.sqrt(e/100))
    gap=diff[0]-diff[1]
    means=[gap[group[loc]==f].mean() for f in set(group[loc])]
    assert abs(np.mean(means)-report[tag]["arms"]["new_same"]["delta"][1])<1e-6
    natural=doc["natural"][ids].astype(float)
    winner=natural.argmax(1)
    labels=gold[loc]
    m=margin(natural,labels)
    h=pred["name8"][ids]
    gap8=margin(h,labels)
    assert abs(np.mean((gap8-m)**2)-report[tag]["forecast"]["name8"]["mse"])<1e-5
    assert np.max(abs(h[::2]-h[1::2]))<.001
    assert all(rows[a]["i"]==rows[b]["i"] and rows[a]["j"]==rows[b]["j"] for a,b in zip(ids[::2],ids[1::2]))
    changed=int(np.sum(winner[::2]!=winner[1::2]))
    minmse=float(np.mean((m[::2]-m[1::2])**2)/4)
    res[tag]=dict(meanGap=float(np.mean(means)),changed=changed,
                  maxAgreement=1-changed/len(ids),mseFloor=minmse,
                  actualMse=float(np.mean((gap8-m)**2)),artifacts=read(B/tag[0]/"audit.json"),
                  perFrame=[dict(white=int((winner[f::2]==9).sum()),correct=int((winner[f::2]==labels[f::2]).sum())) for f in [0,1]])
    print(tag,res[tag])
write(B/"audit.json",res)


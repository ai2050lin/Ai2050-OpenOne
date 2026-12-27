"""Match alias controls and seal replay / analysis protocol before trial scores."""
from p4671_pick import panel, models, B, P, read, write, done, code, seal, np, colors, sys, grade
import itertools, re
from collections import defaultdict

def layout(tag):
    rows=read(B/(tag+"_trial.json"))
    lookup={(r["i"],r["j"],r["kind"]):k for k,r in enumerate(rows)}
    records=[]
    for r in rows:
        a=[v for v,g in zip(r["ids"],r["roles"]) if g==1]
        records.append((len(a),set(a)))
    indices=[i for i in read(B/"chosen.json") if len(panel[i]["names"])==2]
    matched=[]
    for i in indices:
        for j in range(2):
            r=panel[i]
            target=lookup[i,j,0]
            own=lookup[i,1-j,0]
            nt,st=records[target]
            nd,sd=records[own]
            if st & sd:continue
            pool=[]
            for other in indices:
                w=panel[other]
                if i==other or r["domain"]!=w["domain"] or r["gold"]!=w["gold"]:continue
                nw,sw=records[lookup[other,1-j,0]]
                if nw!=nd or st&sw or set(r["names"]) & set(w["names"]):continue
                pool.append((r["family"]!=w["family"],r["genus"]!=w["genus"],
                             qualified[other]!=qualified[i],other))
            if pool:
                cross,_,_,other=min(pool)
                matched.append(dict(i=i,j=j,other=other,within=not cross,
                                    disjoint=True,qualified=qualified[i],both=qualified[i] and qualified[other]))
    # All natural scores and representations. For crossover use each target's other name and matched wrong object.
    mapping={(m["i"],m["j"]):m for m in matched}
    arms=[]
    for k,r in enumerate(rows):
        i,j,f=r["i"],r["j"],r["kind"]
        if i>=len(panel):continue
        if (i,j) in mapping:
            m=mapping[i,j]
            arms.append([k,lookup[i,1-j,f],lookup[m["other"],1-j,f]])
    print(tag,"matched",len(matched),"qual",sum(m["qualified"] for m in matched),"both",sum(m["both"]for m in matched))
    assert all(records[u][0]==records[v][0]for _,u,v in arms)
    write(B/(tag+"_donors.json"),dict(matched=matched,arms=arms))

if __name__=="__main__":
    q=read(B/"qualification.json")["results"]
    qualified=[len(r["names"])==2 and all(all(q[t][i]["strict"])for t in models)for i,r in enumerate(panel)]
    files=[B/k for k in ["qualification.json","chosen.json","registry.csv","trial.md","seal.json","pairs.json"]]
    for tag in models:
        layout(tag)
        files.extend([B/(tag+k)for k in ("_trial.json","_donors.json")])
        files.append(done(tag[0]+"s")/"done.json")
    files.extend(code/k for k in ["p4671_pick.py","p4671_pairs.py","p4671_trials.py","p4671_run.py","p4667_run.py","p4668_run.py"])
    seal(files,"trial_seal.json")

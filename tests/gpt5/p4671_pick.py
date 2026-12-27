from p4671_base import *
import csv, itertools, re
from collections import Counter,defaultdict

panel=read(B/"panel.json")
def score(tag):
    logits=np.load(done(tag[0]+"s")/"scores.npy")
    table=defaultdict(dict)
    for row,x in zip(read(B/(tag+".json")),logits,strict=True):
        table[row["i"],row["name"]][row["frame"]]=int(x.argmax())
    null={k:list(table[len(panel)+j,0].values()) for j,k in enumerate(("flower","object"))}
    results=[]
    for i,r in enumerate(panel):
        y=[list(table[i,j].values()) for j in range(len(r["names"]))]
        stable=[v==[r["gold"]]*2 for v in y]
        strong=[v and null[r["domain"]]!=[r["gold"]]*2 for v in stable]
        results.append(dict(pred=y,stable=stable,strict=strong))
    print(tag,null)
    return results,null

def grade(tags,key,i):
    return [all(data[t][i][key][j] for t in tags) for j in range(len(panel[i]["names"]))]

def count(ids):
    gs=defaultdict(list)
    for i in ids:
        if panel[i]["genus"]:
            gs[panel[i]["genus"]].append(i)
    pairs=[(i,j)for group in gs.values() for i,j in itertools.combinations(group,2) if panel[i]["gold"]!=panel[j]["gold"]]
    return dict(n=len(ids),sameColor=sum(v*(v-1)//2 for v in Counter(panel[i]["gold"]for i in ids).values()),
                groups=len({panel[i]["genus"]for i,j in pairs}),pairs=len(pairs),strongPairs=sum(panel[i]["strong"]and panel[j]["strong"] for i,j in pairs))
def accepted(i,form):
    a=grade(models,"strict",i)
    return dict(first=a[0],any=any(a),both=len(a)==2 and all(a))[form]

def candidate_order(i):
    r=panel[i]
    return (-accepted(i,"both"),-accepted(i,"first"),-r["strong"],r["id"])

def template(name,domain,kind):
    pre="Record:\n"+name
    if kind==0:
        return pre+("\nThe flower color is" if domain=="flower" else "\nThe characteristic color is")
    if domain=="flower":
        words=["flower color","leaf color"]
        cue=["Select","Skip"] if kind==1 else ["Skip","Select"]
    else:
        words=["typical color","typical shape"]
        cue=["Select","Skip"]
    return pre+"\n"+cue[0]+": "+words[0]+"\n"+cue[1]+": "+words[1]+"\nAnswer:"

def buildrows(chosen,tag,folder):
    tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    prefix=tok.encode("Record:\n").ids
    rows=[]
    for i in chosen+[len(panel),len(panel)+1]:
        r=panel[i] if i<len(panel) else dict(domain=["flower","object"][i-len(panel)],names=["Unknown"])
        domain=r["domain"]
        for j,name in enumerate(r["names"]):
            head=tok.encode("Record:\n"+name).ids
            assert head[:len(prefix)]==prefix
            for kind in range(3 if domain=="flower" else 2):
                text=template(name,domain,kind)
                seq=tok.encode(text).ids
                assert seq[:len(head)]==head
                roles=[]
                for pos,v in enumerate(seq):
                    term=tok.decode([v]).strip().lower()
                    if pos<len(prefix) or pos==len(seq)-1:
                        roles.append(0)
                    elif pos<len(head):
                        roles.append(1)
                    elif term in ("select","skip"):
                        roles.append(2)
                    else:
                        roles.append(4)
                if kind:
                    assert roles.count(2)==2,(text,seq,roles)
                rows.append(dict(i=i,j=j,kind=kind,ids=seq,text=text,roles=roles))
    return rows

if __name__=="__main__":
    tags=sys.argv[1:]
    data={};null={}
    for tag in tags:data[tag],null[tag]=score(tag)
    stats={}
    for domain in ("flower","object"):
        for combination in ([tags]+[[tag] for tag in tags] if len(tags)>1 else [tags]):
            for key in ["stable","strict"]:
                indices=[i for i,r in enumerate(panel) if r["domain"]==domain]
                flags={i:grade(combination,key,i)for i in indices}
                item={k:count([i for i,a in flags.items() if fn(a)])for k,fn in
                      [("first",lambda a:a[0]),("any",any),("both",lambda a:len(a)==2 and all(a))]}
                label=domain+"_"+("_".join(combination))+"_"+key
                stats[label]=item
                print(label,[(k,v["n"],v["groups"],v["pairs"])for k,v in item.items()])
    if len(tags)==1:sys.exit()
    assert tuple(tags)==models
    write(B/"qualification.json",dict(stats=stats,results=data,null=null))
    genus=defaultdict(list)
    for i,r in enumerate(panel):
        if r["domain"]=="flower":genus[r["genus"]].append(i)
    # Retain at least one within-genus contrast per genus, both views if available.
    chosen=set()
    for members in genus.values():
        eligible=[i for i in members if accepted(i,"any")]
        stable=[i for i in members if any(grade(models,"stable",i))]
        if len({panel[i]["gold"] for i in stable})>=2:
            chosen.update(stable)
        # Include every model-stable pair of names for the same-color controls.
        chosen.update(i for i in stable if len(panel[i]["names"])==2 and all(grade(models,"stable",i)))
        if not eligible:continue
        chosen.update(eligible)
        for i in eligible:
            for same in [True,False]:
                pool=[j for j in members if j!=i and (panel[i]["gold"]==panel[j]["gold"])==same]
                if pool:chosen.add(min(pool,key=candidate_order))
    for i,r in enumerate(panel):
        if r["domain"]=="object" or r["genus"]=="Achillea":chosen.add(i)
    selected=sorted(chosen)
    print("retained",len(selected))
    write(B/"chosen.json",selected)
    for tag,folder in zip(tags,[Q,G]):
        rows=buildrows(selected,tag,folder)
        print(tag,len(rows),max(map(lambda r:len(r["ids"]),rows)))
        write(B/(tag+"_trial.json"),rows)
    with (B/"registry.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.writer(f)
        out.writerow(["index","id","domain","family","genus","label","strong","names","stable","strict","qwen","glm","trial"])
        for i,r in enumerate(panel):
            out.writerow([i,r["id"],r["domain"],r["family"],r["genus"],colors[r["gold"]],r["strong"]," | ".join(r["names"]),
                          grade(tags,"stable",i),grade(tags,"strict",i),data["qwen"][i]["pred"],data["glm"][i]["pred"],int(i in chosen)])

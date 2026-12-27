"""Freeze donor identities and held-out prompts before observing new answers."""
import csv
from collections import Counter
import p4671_base as old
from p4671_base import ROOT, code, P, Q, G, read, write, sha, models, colors, Tokenizer, check_write, np, time

B = P/"p4672"
U = P/"p4671"
spec = code/"p4672_groups.txt"


def table(name):
    with (U/name).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def material():
    old_items = read(U/"panel.json")
    used = {name.lower() for r in old_items for name in r["names"]}
    items = []
    for line in spec.read_text("utf8").splitlines():
        if not line.strip():
            continue
        family, groups = line.split(" ", 1)
        for group in groups.split(" | "):
            color, nouns = group.split(" ", 1)
            while nouns:
                left, rest = nouns.split("/", 1)
                right, _, nouns = rest.partition(" ")
                assert left.lower() not in used and right not in used, (left,right)
                used.update([left.lower(),right])
                items.append(dict(names=[left,right],family=family,gold=colors.index(color),domain="new"))
    for r in table("confirmed.csv"):
        if r["domain"]=="object" and r["strict_both"]=="1":
            items.append(old_items[int(r["index"])] | dict(domain="old"))
    pairs = [r for r in table("comparison.csv") if r["domain"]=="flower" and r["unit"]=="genus"
             and r["level"]=="stable" and r["form"]=="any" and r["same"]=="False"]
    assert len(pairs)==25
    mapping={}
    for pair in pairs:
        for field in ["i","h"]:
            i=int(pair[field])
            if i not in mapping:
                mapping[i]=len(items)
                items.append(old_items[i] | dict(domain="plant"))
    return items, pairs, mapping


def prompts(items, tokenizer):
    prefix="Record:\n"
    start=len(tokenizer.encode(prefix).ids)
    rows=[]
    for i,item in enumerate(items):
        flower=item["domain"]=="plant"
        noun="flower color" if flower else "color"
        endings=["\nWhat is its usual "+noun+"? Reply with one word:\nAnswer:",
                 "\nMost commonly observed "+noun+" in daylight:"]
        for j,name in enumerate(item["names"]):
            head=tokenizer.encode(prefix+name).ids
            for f,ending in enumerate(endings):
                text=prefix+name+ending
                ids=tokenizer.encode(text).ids
                assert ids[:len(head)]==head and head[:start]==tokenizer.encode(prefix).ids
                rows.append(dict(i=i,j=j,f=f,text=text,ids=ids,start=start,n=len(head)-start))
    return rows


def prepare():
    check_write(B,12<<30)
    assert not (B/"seal.json").exists()
    B.mkdir(exist_ok=True)
    items,pairs,mapping=material()
    items.extend(dict(names=[v],domain="null",family="null",gold=-1) for v in ("Unknown","Item","Sample"))
    panels=[prompts(items,Tokenizer.from_file(str(folder/"tokenizer.json"))) for folder in (Q,G)]
    keys={(r["i"],r["j"],r["f"]):k for k,r in enumerate(panels[0])}

    def lengths(i,j):
        return [rows[keys[i,j,0]]["n"] for rows in panels]

    def add(kind,i,j,h,l,u,v):
        for f in range(2):
            ix=keys[i,j,f]
            a,b=keys[h,l,f],keys[u,v,f]
            triples.append(dict(domain=kind,group=items[i].get("genus") if kind=="plant" else items[i]["family"],
                                i=i,j=j,f=f,target=ix,own=a,other=b,other_id=u,
                                equal=lengths(h,l)==lengths(u,v),name=items[i]["names"][j],
                                alias=items[h]["names"][l],control=items[u]["names"][v],
                                gold=items[i]["gold"],rival=items[u]["gold"]))

    triples=[]
    for i,r in enumerate(items):
        if r["domain"] not in ("old","new"):
            continue
        candidates=[k for k,t in enumerate(items) if t["domain"]==r["domain"] and t["family"]==r["family"] and k!=i]
        for j in range(2):
            def cost(k):
                diffs=[abs(a-b) for a,b in zip(lengths(i,1-j),lengths(k,1-j))]
                return (sum(diffs),max(diffs),(k-i)%len(items))
            for condition in ("same","different"):
                pool=[k for k in candidates if (items[k]["gold"]==r["gold"])==(condition=="same")]
                if pool:
                    add(r["domain"]+"_"+condition,i,j,i,1-j,min(pool,key=cost),1-j)
    for pair in pairs:
        x,y=mapping[int(pair["i"])],mapping[int(pair["h"])]
        for i,j,u,v in [(x,int(pair["j"]),y,int(pair["l"])),(y,int(pair["l"]),x,int(pair["j"]))]:
            other=1-j if len(items[i]["names"])==2 else j
            add("plant",i,j,i,other,u,v)
    print(Counter(x["domain"] for x in items),Counter(x["domain"] for x in triples))
    print("new",len(set(x["family"] for x in items if x["domain"]=="new")))
    for tag,rows in zip(models,panels):
        write(B/(tag+".json"),rows)
        print(tag,len(rows),max(len(r["ids"]) for r in rows))
    write(B/"panel.json",items)
    write(B/"triples.json",triples)


if __name__=="__main__":
    prepare()


"""Balanced role/order prompts and direct controls at the same name prefix."""
from p4674_panel import P, ROOT, code, Q, G, models, colors, read, write, sha, check_write, Tokenizer, old, np, csv, time
import sys

B=P/"p4677"
U=P/"p4674"
words={"train":[("Use","Skip"),("Choose","Exclude")],"test":[("Target","Ignore"),("Select","Avoid")]}
parts={"train":["outside","inside"],"test":["exterior","interior"]}


def templates(split):
    for w,(pos,neg) in enumerate(words[split]):
        for r in [1,-1]:
            for p in [1,-1]:
                a,b=(pos,neg) if r==1 else (neg,pos)
                x,y=parts[split][::(-p)]
                yield w,r,p,int(r==p),f"\n{a}: {x}\n{b}: {y}\nColor:"
    for w,word in enumerate(["What","Which"]):
        for focus,part in enumerate(parts[split]):
            yield w,0,0,focus,f"\n{word} color is the {part}? Answer:"


def make():
    check_write(B,15<<30)
    B.mkdir(exist_ok=True)
    assert not (B/"seal.json").exists()
    panel=read(U/"panel.json")
    for tag,folder in zip(models,(Q,G)):
        tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
        pre="Record:\n"
        start=len(tok.encode(pre).ids)
        for split,group in panel.items():
            names=[n for item in group for n in item["names"]]
            sizes=[len(tok.encode(pre+n).ids)-start for n in names]
            controls=["Unknown"+" item"*(i-1) for i in range(1,max(sizes)+1)]
            rows=[]
            for ix,name in enumerate(names+controls):
                head=tok.encode(pre+name).ids
                end=len(head)
                assert head[:start]==tok.encode(pre).ids
                if ix>=len(names):
                    assert end-start==ix-len(names)+1
                for frame,(w,r,p,f,tail) in enumerate(templates(split)):
                    ids=tok.encode(pre+name+tail).ids
                    assert ids[:end]==head
                    assert len(ids)-end==(11 if r else 9), (tail,tok.encode(tail).tokens)
                    rows.append(dict(i=ix,frame=frame,w=w,r=r,p=p,focus=f,text=pre+name+tail,ids=ids,
                                     start=start,end=end,part=end+(7 if r else 5)))
            for i in range(0,len(rows),12):
                for j in (0,4):
                    assert len({tuple(sorted(r["ids"])) for r in rows[i+j:i+j+4]})==1
            print(tag,split,len(rows),max(sizes),[tok.decode([x]) for x in rows[0]["ids"]])
            write(B/f"{tag}_{split}.json",rows)
    write(B/"panel.json",panel)


def seal():
    assert not (B/"seal.json").exists()
    old.verify(U/"seal.json")
    assert sha(U/"final.json")=="d8e91bd98e8b04675294ce665125995733503d2d34a1e9e5488e3a9d8ff05a8c"
    assert sha(U/"panel.json")==sha(B/"panel.json")
    paths=[ROOT/f for f in read(U/"seal.json")]+[U/"final.json",B/"protocol.md",*B.glob("*.json"),*code.glob("p4677_*.py")]
    write(B/"seal.json",{str(f.relative_to(ROOT)):sha(f) for f in paths})


if __name__=="__main__":
    seal() if sys.argv[1:] else make()

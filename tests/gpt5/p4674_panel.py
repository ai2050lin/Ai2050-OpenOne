"""Direct two-part questions, crossed objects. Reserve frame 0 for qualification."""
from p4673_panel import P,ROOT,code,Q,G,models,colors,read,write,sha,check_write,Tokenizer,old,np,csv,time
import sys

B=P/"p4674"
prev=P/"p4673"
pairs=code/"p4674_pairs.txt"
frames={
 "train":["What color is the {}? Answer:", "The usual color on the {} is", "Which color is on the {}? Answer:"],
 "test":["What is the color of the {}?", "What color would you see on the {}? Answer:", "On the {}, the typical color is"]
}


def make():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/"seal.json").exists()
    train=read(prev/"panel.json")["test"]
    seen={name.lower() for r in train+read(P/"p4671/panel.json")+read(P/"p4672/panel.json") for name in r["names"]}
    test=[]
    for group,line in enumerate(pairs.read_text("utf8").splitlines()):
        for item in line.split("|"):
            en,zh,a,b=item.split("/")
            assert not seen.intersection([en.lower(),zh]),item
            seen.update([en.lower(),zh])
            test.append(dict(names=[en,zh],outer=colors.index(a),inner=colors.index(b),group=group))
    assert len(test)==80
    panel=dict(train=train,test=test)
    write(B/"panel.json",panel)
    for tag,folder in zip(models,(Q,G)):
        tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
        prefix="Record:\n"
        start=len(tok.encode(prefix).ids)
        for split,items in panel.items():
            rows=[]
            for i,obj in enumerate(items):
                for j,name in enumerate(obj["names"]):
                    header=tok.encode(prefix+name).ids
                    assert header[:start]==tok.encode(prefix).ids
                    for f,pattern in enumerate(frames[split]):
                        for focus in ["outside","inside"]:
                            text=prefix+name+"\n"+pattern.format(focus)
                            ids=tok.encode(text).ids
                            assert ids[:len(header)]==header
                            rows.append(dict(text=text,ids=ids,start=start,end=len(header),i=i,j=j,f=f))
            for f in range(3):
                x=[r["ids"][r["end"]:] for r in rows if r["f"]==f]
                assert x[::2]==[x[0]]*(len(x)//2) and x[1::2]==[x[1]]*(len(x)//2)
                print(tag,split,f,len(x[0]),len(x[1]))
                assert len(x[0])==len(x[1]) and sum(a!=b for a,b in zip(*x[:2]))==1 and x[0][-1]==x[1][-1]
            write(B/f"{tag}_{split}.json",rows)


def lock():
    assert not (B/"seal.json").exists()
    prior=read(prev/"final.json")["files"]
    files=[ROOT/f for f,h in prior.items() if f.endswith(".py") or f.endswith("panel.json")]
    for file in files:
        assert sha(file)==prior[file.relative_to(ROOT).as_posix()]
    old.verify(prev/"seal.json")
    paths=files+[ROOT/f for f in read(prev/"seal.json")]+[prev/"final.json",pairs,B/"protocol.md",*B.glob("*.json"),*code.glob("p4674_*.py")]
    write(B/"seal.json",{str(f.relative_to(ROOT)):sha(f) for f in paths})


if __name__=="__main__":
    lock() if sys.argv[1:] else make()

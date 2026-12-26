"""P4671 local data, provenance and qualification."""
from p4669_base import P, ROOT, code, Q, G, read, write, check_write, sha, Tokenizer, Path, np, time
import sys

B = P / "p4671"
sources = [P/"p4632/pool.json", P/"p4664/words.json"]
models = ("qwen","glm")
colors = "black blue brown gray green orange pink purple red white yellow".split()
# Exploratory market name groups, separate from botanical catalog species.
market = {"Citrus": "lime lemon tangerine clementine",
          "Prunus": "cherry plum apricot", "Solanum":"tomato eggplant",
          "Brassica":"broccoli cauliflower cabbage turnip", "Raphanus":"radish daikon"}
def verify(manifest):
    for file,digest in read(manifest).items():
        if "model-" in file:
            print(time.strftime("%T"),file,flush=True)
        assert sha(ROOT/file)==digest,file

def make():
    check_write(B,15<<30)
    B.mkdir(exist_ok=True)
    assert not (B/"source.json").exists()
    old=P/"p4669"
    assert sha(old/"final.json")=="a31a107b640074459dfb04a9038409fa60ccf711a89b059e029ab2b2419ecd90"
    files={k:v for k,v in read(old/"source.json").items() if "models" in k or "4609" in k}
    for f in sources:
        auth={Path(k).as_posix():v for k,v in read(f.parent/"final.json")["files"].items()}
        key=f.relative_to(ROOT).as_posix()
        files[key]=auth[key]
    for f in [old/"final.json",old/"source.json",P/"p4670/review.json",*sources]:
        files[str(f.relative_to(ROOT))]=sha(f) if f not in sources else files[f.relative_to(ROOT).as_posix()]
    for k in [*sources]:
        assert sha(k)==files[k.relative_to(ROOT).as_posix()]
    write(B/"source.json",files)
    verify(B/"source.json")
    panel=[]
    for r in read(sources[0]):
        if r["k"]==0:
            panel.append({k:r[k] for k in ("names","id","family","genus","gold","strong")}|dict(domain="flower"))
    for i,r in enumerate(read(sources[1])):
        group=next((k for k,v in market.items() if r["names"][0] in v.split()),None)
        panel.append(dict(domain="object",family=r["group"],genus=group, names=r["names"],gold=r["gold"],id="obj"+str(i),strong=False))
    assert len(panel)==2544
    write(B/"panel.json",panel)
    for tag,folder in zip(models,(Q,G)):
        tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
        rows=[]
        for i,r in enumerate(panel+[dict(names=["Unknown"],domain=d) for d in ("flower","object")]):
            for j,name in enumerate(r["names"]):
                if r["domain"]=="flower":
                    phrases=["Flower color","The blossoms are usually"]
                else:
                    phrases=["Typical color","Its usual color is"]
                texts=["Subject:\n"+name+"\n"+phrases[0]+":","Entry:\n"+name+"\n"+phrases[1]]
                for q,text in enumerate(texts):
                    rows.append(dict(i=i,name=j,frame=q,text=text,ids=tok.encode(text).ids))
        print(tag,len(rows),max(len(r["ids"]) for r in rows))
        write(B/(tag+".json"),rows)

def seal(files,output):
    assert not (B/output).exists()
    write(B/output,{str(f.relative_to(ROOT)):sha(f) for f in files})

def run(fn):
    import p4612_base as runner
    runner.B=B
    verify(B/"seal.json")
    runner.start(fn)

def done(stage):
    d=B/stage
    for f,h in read(d/"done.json").items():
        assert sha(d/f)==h
    assert read(d/"plan.json")["seal"]==sha(B/"seal.json")
    return d

if __name__=="__main__":
    make()

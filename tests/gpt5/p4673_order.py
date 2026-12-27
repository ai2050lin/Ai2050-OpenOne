"""Post-hoc complete order reversal and single target controls, including watermelon."""
from p4673_train import *
from p4673_metrics import load,save,interval,inner,outer,panel

def setup():
    paths=[code/"p4673_order.py",B/"locked.json"]
    for tag,folder in zip(models,(Q,G)):
        tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
        rows=[]
        for r in read(B/(tag+"_test.json"))[::33]:
            initial=r["text"].split("\nColor")[0]
            suffixes=["Color as usual\nUse: interior\nSkip: exterior\nAnswer:",
                      "Color as usual\nUse: exterior\nAnswer:","Color as usual\nUse: interior\nAnswer:",
                      "What color is the outside? Answer:","What color is the inside? Answer:",
                      "Exterior color:","Interior color:"]
            if r["i"]<2:
                suffixes+=["What color is its rind? Answer:","What color is its flesh? Answer:",
                           "The color of the rind is","The color of the flesh is"]
            for f,tail in enumerate(suffixes):
                text=initial+"\n"+tail
                ids=tok.encode(text).ids
                assert ids[:r["end"]]==r["ids"][:r["end"]]
                rows.append(dict(text=text,ids=ids,f=f,i=r["i"],j=r["j"]))
        path=B/(tag+"_order.json")
        write(path,rows)
        paths.append(path)
    assert not (B/"order_seal.json").exists()
    write(B/"order_seal.json",{str(k.relative_to(ROOT)):sha(k) for k in paths})


@t.no_grad()
def probe():
    s.init_scores()
    rows=read(B/(s.tag+"_order.json"))
    x,last=runner.inputs([r["ids"] for r in rows])
    s.log("order "+str(len(rows)),1)
    for k in range(40):
        s.fwd(x,k,48)
        if k%3==0:
            s.log("B"+str(k),2+int(95*(k+1)/40))
    scores=cpu(s.score(x,last))
    assert np.isfinite(scores).all()
    np.save(s.out/"order.npy",scores)


def score(tag):
    path=B/(tag[0]+"o")
    assert sha(path/"order.npy")==read(path/"done.json")["order.npy"]
    order=np.load(path/"order.npy").astype(float)
    rows=read(B/(tag+"_order.json"))
    z=load(tag)[0]["natural"]
    sel=[order[[j for j,r in enumerate(rows) if r["f"]==f]] for f in range(11)]
    blocks={"orig":z[:,:2],"reverse":np.stack([z[:,32],sel[0]],1)}
    for j,key in enumerate(["single","question","short","part","completion"]):
        blocks[key]=np.stack(sel[2*j+1:2*j+3],1)
    data={}
    details=[]
    for k,x in blocks.items():
        n=len(x)
        labels=np.stack([outer,inner],1)[:n]
        eligible=labels[:,0]!=labels[:,1]
        wins=x.argmax(2)
        both=(wins==labels).all(1)&eligible
        data[k]=dict(eligible=int(eligible.sum()),both=int(both.sum()),n=n,
                     total=int((wins==labels).sum()),examples=[[colors[a],colors[b]] for a,b in wins[:4]])
        for j,(a,b) in enumerate(wins):
            details.append(dict(name=panel[j//2]["names"][j%2],frame=k,outer=colors[a],inner=colors[b]))
    data["order"]=dict(stableCorrect=int(((blocks["orig"].argmax(2)==blocks["reverse"].argmax(2))&
                   (blocks["orig"].argmax(2)==np.stack([outer,inner],1))).all(1)[outer!=inner].sum()),
                   flipOutside=int((z[:,0].argmax(1)!=z[:,32].argmax(1)).sum()),
                   flipInside=int((z[:,1].argmax(1)!=sel[0].argmax(1)).sum()))
    save(tag+"_order.csv",details)
    write(B/(tag+"_order_results.json"),data)
    print(tag,data)


if __name__=="__main__":
    if sys.argv[1]=="lock":
        setup()
    else:
        old.verify(B/"order_seal.json")
        if sys.argv[1]=="score":
            for key in models:
                score(key)
        else:
            run(probe)


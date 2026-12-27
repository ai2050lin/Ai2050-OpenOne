"""Build parallel, name-first color queries for factorial tests."""
from p4672_panel import P,ROOT,code,Q,G,models,colors,read,write,sha,check_write,Tokenizer,old,np,csv,time
import sys
B=P/"p4673"
U=P/"p4672"
source=code/"p4673_pairs.txt"
factors=["focus","wording","format","light","distance"]
schedules=[(i,j) for j in range(5) for i in [0,1<<j]]
# Each transition is evaluated in both directions at a common anchor.
edges=[(a,a^(1<<j),j) for a,j in schedules]


def text_tail(split,index):
    focus,word,fmt,light,gap=[(index>>j)&1 for j in range(5)]
    if split=="train":
        parts=["outside","inside"]
        verbs=[("Choose","Ignore"),("Pick","Hide")][word]
        context=["as usual","in daylight"][light]
        last="Color:"
    else:
        parts=["exterior","interior"]
        verbs=[("Use","Skip"),("Keep","Drop")][word]
        context=["as usual","in daylight"][light]
        last="Answer:"
    if index==32:
        parts.reverse()
        focus=1
    clauses=[verbs[focus]+": "+parts[0],verbs[1-focus]+": "+parts[1]]
    return "\n"+("\n" if not fmt else " | ").join(["Color "+context,*clauses,last])


def materials():
    train=[x for x in read(P/"p4671"/"panel.json")[2133:] if x["family"] in ("果实","蔬菜","食品","食物","日用品")]
    train=sorted(train,key=lambda x:sha_name(x["names"][0]))[:48]
    assert len(train)==48
    seen={name.lower() for d in (U,P/"p4671") for v in read(d/"panel.json") for name in v["names"]}
    test=[]
    for line in source.read_text("utf8").splitlines():
        key,left,right=line.split("|")
        group,gold=key.split()
        for item in [left,right]:
            en,zh,inside=item.split("/")
            assert not {en.lower(),zh}&seen, item
            seen.update([en.lower(),zh])
            test.append(dict(family=group,names=[en,zh],outer=colors.index(gold),inner=colors.index(inside)))
    assert len(test)==48
    return dict(train=train,test=test)


def sha_name(name):
    from hashlib import sha256
    return sha256(("4673"+name).encode()).hexdigest()


def build():
    check_write(B,14<<30)
    B.mkdir(exist_ok=True)
    assert not (B/"seal.json").exists()
    data=materials()
    write(B/"panel.json",data)
    for tag,folder in zip(models,(Q,G)):
        tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
        for split,panel in data.items():
            prompt="Record:\n"
            pre=tok.encode(prompt).ids
            seq=[]
            for i,item in enumerate(panel):
                for j,name in enumerate(item["names"]):
                    head=tok.encode(prompt+name).ids
                    assert head[:len(pre)]==pre
                    for k in range(32 if split=="train" else 33):
                        text=prompt+name+text_tail(split,k)
                        ids=tok.encode(text).ids
                        assert ids[:len(head)]==head
                        seq.append(dict(i=i,j=j,f=k,text=text,ids=ids,start=len(pre),end=len(head),gap=4*((k>>4)&1)))
            assert all(len(v["ids"])-v["end"]==15 for v in seq)
            print(tag,split,len(seq),max(len(v["ids"])for v in seq))
            write(B/f"{tag}_{split}.json",seq)


if __name__=="__main__":
    build()


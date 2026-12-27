"""Same ending. Two equal-length distractor orders plus short and padded controls."""
from p4677_panel import *
U=B
B=P/"p4678"
depths=(0,4,8,14)
def patterns(train):
    w,link,extra,art,parts=(("which","as opposed to","For a typical example here","the",["outside","inside"])
          if train else ("what","in contrast to","In a typical example here","its",["exterior","interior"]))
    for frame in range(4):
        for i,x in enumerate(parts):
            q=f"{w} color is {art} {x}"
            other=f"{link} the {parts[1-i]}"
            yield [q.capitalize(),extra+", "+q,other.capitalize()+", "+q,q.capitalize()+", "+other][frame]+"? Answer:"


def make():
    check_write(B,14<<30)
    B.mkdir(exist_ok=True)
    assert not (B/"seal.json").exists()
    data=read(U/'panel.json')
    write(B/'panel.json',data)
    for tag,path in zip(models,[Q,G]):
        tok=Tokenizer.from_file(str(path/"tokenizer.json"))
        pre="Record:\n"
        start=len(tok.encode(pre).ids)
        for split,items in data.items():
            names=sum([item["names"] for item in items],[])
            lengths=[len(tok.encode(pre+n).ids)-start for n in names]
            controls=["Unknown"+" item"*k for k in range(max(lengths))]
            rows=[]
            for i,name in enumerate(names+controls):
                prefix=pre+name
                header=tok.encode(prefix).ids
                end=len(header)
                if i>=len(names):
                    assert end-start==i-len(names)+1
                for j,q in enumerate(patterns(split=="train")):
                    text=prefix+"\n"+q
                    ids=tok.encode(text).ids
                    assert ids[:end]==header and len(ids)-end==(9 if j<2 else 15),(text,tok.encode(text).tokens)
                    rows.append(dict(i=i,frame=j//2,inner=j%2,start=start,end=end,ids=ids,text=text))
                for j in range(0,8,2):
                    a,b=rows[-8+j:-6+j] if j<6 else rows[-2:]
                    diff=[k-end for k,(u,v) in enumerate(zip(a["ids"],b["ids"])) if u!=v]
                    assert diff==[[5],[11],[5,11],[5,11]][j//2]
                assert rows[-4]["ids"][end+5]==rows[-2]["ids"][end+11]
            write(B/f"{tag}_{split}.json",rows)
            print(tag,split,len(rows))


def seal():
    assert not (B/'seal.json').exists()
    old.verify(B/'verified.json')
    files=[B/'protocol.md',*B.glob('*.json'),*code.glob('p4678_*.py'),
           *[code/f for f in ('p4609_stream.py','p4612_base.py','p4667_run.py','p4668_run.py','p4677_panel.py')],
           U/'panel.json',*[U/(k+'t')/f for k in 'qg' for f in ['operations.npz','groups.json']]]
    for k in models:
        files.append(P/'p4609'/f'{k}.json')
    write(B/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in files})


if __name__=="__main__":
    seal() if sys.argv[1:] else make()

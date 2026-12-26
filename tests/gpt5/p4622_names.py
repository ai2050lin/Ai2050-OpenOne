from p4622_base import *
def main():
    check_write(U,1<<22)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=read(U/'rows.json')
    rows=[]
    for frame in range(2):
        for z in range(51):
            names=[r['name']for r in rr[12*z:12*z+4]]
            for i,n in enumerate(names):
                kind='common' if i<2 else 'scientific'
                prompt=['Plant name: '+n+'\nIts '+kind+' name is:',n+'\nCorresponding '+kind+' name:'][frame]
                a,b=[tok.encode(prompt+' '+names[k]).ids for k in (i^2,i^3)]
                j=next((p for p,(x,y)in enumerate(zip(a,b))if x!=y),min(len(a),len(b)))
                assert j<len(a) and j<len(b) and a[:j]==b[:j] and tok.encode(prompt).ids==a[:len(tok.encode(prompt).ids)]
                rows.append(dict(ids=a[:j],prompt=prompt,positive=a[j],negative=b[j],pair=z+50,name=n,answer=names[i^2],other=names[i^3],frame=frame))
    print(len(rows),max(len(r['ids'])for r in rows))
    write(U/'names.json',rows)
    write(U/'names-lock.json',{p.name:sha(p)for p in [U/'names.json',U/'binding.md']})
if __name__=='__main__':main()

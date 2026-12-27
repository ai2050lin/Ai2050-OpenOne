"""Choose each noun once and forbid any cross-name wordpiece in either tokenizer."""
from p4691_pool import *
from scipy.optimize import milp,LinearConstraint,Bounds
queries=['Consider the {}.\nWhat is its usual color? Answer:',
         'Think about the {}.\nName its typical color. Answer:']
def choose():
    data=catalog()
    names=[w for w in data if len(data[w][1])<=2]
    constraints=collections.defaultdict(set)
    bounds={}
    for i,w in enumerate(names):
        c,a,b=data[w]
        key=(c,len(a))
        constraints[key].add(i)
        count=7*len(a)
        bounds[key]=(count,count)
        for m,tokens in enumerate([a,b]):
            for token in tokens:
                constraints[m,token].add(i)
                bounds[m,token]=(0,1)
    mat=np.zeros((len(bounds),len(names)))
    for j,k in enumerate(bounds):mat[j,list(constraints[k])]=1
    low,high=np.asarray(list(bounds.values())).T
    rng=np.random.default_rng(4691)
    sol=milp(rng.random(len(names)),integrality=1,bounds=Bounds(0,1),
             constraints=LinearConstraint(mat,low,high))
    assert sol.success,sol.message
    keep=[w for w,v in zip(names,sol.x) if v>.5]
    packs=[]
    for c in vocabulary:
        one,two=[rng.permutation([w for w in keep if data[w][0]==c and len(data[w][1])==n]).tolist()for n in (1,2)]
        packs.append([[w,*two[2*i:2*i+2]]for i,w in enumerate(one)])
    return np.asarray(packs).transpose(1,0,2)
def make():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    packs=choose()
    write(B/'packs.json',packs.tolist())
    for tag,folder in zip(models,[Q,G]):
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        seen={}
        for subset,selection in [('dev',packs[:3]),('test',packs[3:])]:
            rows=[]
            for block in selection:
                for group,nouns in zip(vocabulary,block):
                    for word in nouns:
                        for f,frame in enumerate(queries):
                            start=frame.split('{}')[0]
                            text=frame.format(word)
                            ids=tok.encode(text).ids
                            before=tok.encode(start.rstrip()).ids
                            prefix=tok.encode(start+word).ids
                            assert ids[:len(prefix)]==prefix and prefix[:len(before)]==before
                            for piece in prefix[len(before):]:
                                assert seen.setdefault(piece,word)==word
                            rows.append(dict(word=word,group=group,frame=f,text=text,ids=ids,id=len(rows),
                                             lo=len(before),hi=len(prefix)))
            write(B/f'{tag}_{subset}.json',rows)
            print(tag,subset,len(rows),collections.Counter(len(r['ids'])for r in rows))
if __name__=='__main__':make()

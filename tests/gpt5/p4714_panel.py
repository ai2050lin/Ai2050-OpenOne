from p4713_panel import *
p13=R
R=P/'p4714'
NF=32
NT=48
def newgroups():
    used={s for x in read(prev/'groups.json') for s in x['names']}
    used.update(w for x in read(p13/"groups.json") for w in x["names"])
    used.update(w for x in read(prev02/'groups.json')for w in x['words']+[x['ref']])
    for f in (prev06,prev07,prev08,prev09,prev10):
        used.update(w for x in read(f/'groups.json') for w in x['names'])
    toks=[Tokenizer.from_file(str(p/'tokenizer.json'))for p in MODELS.values()]
    rng=np.random.default_rng(4714)
    pool=[]
    for theme,(a,b) in extra.items():
        for l,r in product(a.split(),b.split()):
            w=l+' '+r
            ids=[tok.encode(' '+w,add_special_tokens=False).ids for tok in toks]
            if w not in used and l not in colors and r not in colors and all(len(z)==2 for z in ids):
                pool.append((w,theme,{(i,y) for i,q in enumerate(ids)for y in q}))
    result=[]
    for g in range(NT):
        rng.shuffle(pool)
        names=[];cats=[];u=set()
        for w,c,v in pool:
            if c not in cats and u.isdisjoint(v) and w not in used:
                names.append(w);cats.append(c);u|=v;used.add(w)
                if len(names)==2:break
        assert len(names)==2
        result.append(dict(names=names,categories=cats))

    return [dict(names=[g['names'][0],g['names'][2]],categories=[g['categories'][0],g['categories'][2]])for g in read(p13/'groups.json')]+result
def panel14(tag,gs):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def piece(s):return tok.encode(' '+s,add_special_tokens=False).ids
    def row(s):return dict(text=s,ids=tok.encode(s).ids)
    name=[];single=[];first=[];bridge=[];main=[]
    def make(g,hint,r,q,a,f,u):
        pair=gs[g]['names'];symbols=('AB','XY')[u];w=['Group','Tag'][f]
        attr=['north','south']
        def part(j):return f'{w} {symbols[a^j]}: The {pair[j]} is marked {attr[j]}.'
        hintword=['none',*attr][hint]
        verb=['Choose','Select'][f]
        op=[['matching','opposite'],['same','other']][f][r]
        stem=f'{part(0)} {part(1)} Hint: {hintword}. Reference: {symbols[q]}. {verb} the {op} {w.lower()}.'
        item=row(stem+' What color is its object? The answer:')
        z=item['ids']
        assert len(z)==42+dict(qwen=0,glm=2,llama=1)[tag],(tag,stem,tok.encode(stem).tokens)
        for j in (0,1):
            assert z[-38+10*j:-36+10*j]==piece(pair[j])
        assert z[-12]==piece(op)[0] and z[-16]==piece(symbols[q])[0]
        if g>=NF:name.append(dict(g=g,target=a^q^r,**row(stem+' The selected object is the')))
        return dict(g=g,hint=hint,other=r,ref=q,assignment=a,frame=f,symbols=u,target=a^q^r,**item)
    for g,gr in enumerate(gs):
        f=int(g>=NF)
        if f:
            for w in gr['names']:
                for frame in ['Here is the {}. What color is it? The answer:','Here is the {}. Its usual color is:']:
                    single.append(row(frame.format(w)))
            first.append([piece(w)[0] for w in gr['names']])
        for h in range(3):
            for r,q,a in product(range(2),repeat=3):
                main.append(make(g,h,r,q,a,f,f))
    for g in range(NF,NF+NT):
        for f,u in [(0,0),(0,1),(1,0)]:
            for r,q,a in product(range(2),repeat=3):bridge.append(make(g,0,r,q,a,f,u))
    for data in [main,bridge]:
        for i,v in enumerate(data):
            for step,indices in [(1,[-41,-31]),(2,[-16]),(4,[-12])]:
                assert [j-len(v['ids'])for j,(a,b)in enumerate(zip(v['ids'],data[i^step]['ids']))if a!=b]==indices
                assert v['target']!=data[i^step]['target']
    assert all(len(set(j))==2 for j in first)
    assert len(set(r['text']for r in main+bridge))==len(main+bridge)
    return dict(model=describe(tag),colors=read(p13/f'{tag}.json')['colors'],main=main,bridge=bridge,name=name,single=single,first=first)
if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    gs=newgroups();assert len(gs)==NT+NF
    write(R/'groups.json',gs)
    for tag in MODELS:
        d=panel14(tag,gs);write(R/(tag+'.json'),d);print(tag,len(d['main']),len(d['name']),d['main'][NF*24]['text'])

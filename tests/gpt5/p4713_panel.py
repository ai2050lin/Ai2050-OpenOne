from p4712_panel import *
prev=R
R=P/'p4713'
G13=32
E=8*G13
M=4*E
families=[('swift','fast','brave'),('tiny','small','loud'),('clever','smart','warm'),('pretty','beautiful','slow'),
          ('sick','ill','gentle'),('strong','powerful','funny'),('neat','tidy','rude'),('huge','enormous','lazy')]
def choose():
    used={s for x in read(prev/'groups.json') for s in x['names']}
    used.update(w for x in read(prev02/'groups.json')for w in x['words']+[x['ref']])
    for f in (prev06,prev07,prev08,prev09,prev10):
        used.update(w for x in read(f/'groups.json') for w in x['names'])
    toks=[Tokenizer.from_file(str(p/'tokenizer.json'))for p in MODELS.values()]
    rng=np.random.default_rng(4713)
    pool=[]
    for theme,(a,b) in extra.items():
        for l,r in product(a.split(),b.split()):
            w=l+' '+r
            ids=[tok.encode(' '+w,add_special_tokens=False).ids for tok in toks]
            if w not in used and l not in colors and r not in colors and all(len(z)==2 for z in ids):
                pool.append((w,theme,{(i,y) for i,q in enumerate(ids)for y in q}))
    result=[]
    for g in range(G13):
        rng.shuffle(pool)
        names=[];cats=[];u=set()
        for w,c,v in pool:
            if c not in cats and u.isdisjoint(v) and w not in used:
                names.append(w);cats.append(c);u|=v;used.add(w)
                if len(names)==3:break
        assert len(names)==3
        result.append(dict(names=names,categories=cats))
    return result
def panel(tag,gs):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def ids(w):return tok.encode(' '+w,add_special_tokens=False).ids
    def row(text):
        z=tok.encode(text).ids
        return dict(text=text,ids=z)
    def make(g,pos,letter,inv,on,focus,lex=0,frame=0):
        names=gs[g]['names'];cue,adj,alt=families[(g%8)^lex]
        word='Group'if frame else'Team'
        labels=[adj,alt,cue]
        def part(i):
            c='AB'[letter^int(i==2 and not on)]
            return f'{word} {c}: The {labels[i]} object is the {names[i]}.'
        order=[1,0,2]if pos else[2,0,1]
        text=' '.join(map(part,order))+' '+('Outside'if inv else'Inside')+' '+word.lower()+' '+'AB'[inv^letter]+(', pick the 'if frame else', select the ')+(alt if focus else cue)+' object. What color is it? The answer:'
        r=row(text)
        assert len(r['ids'])==50+dict(qwen=0,glm=2,llama=1)[tag],(text,tok.encode(text).tokens)
        for j,k in enumerate(order):assert r['ids'][-42+11*j:-40+11*j]==ids(names[k])
        return dict(g=g,pos=pos,letter=letter,outside=inv,active=on,focus=focus,lex=lex,frame=frame,**r)
    rows=[make(g,*b)for g in range(G13)for b in product(range(2),repeat=5)]
    for i,r in enumerate(rows):
        for step,idx in [(1,[-11]),(2,[-27 if r['pos']else -49]),(4,[-17,-15]),(8,[-49,-38,-27,-15])]:
            assert [k-len(r['ids'])for k,(a,b)in enumerate(zip(r['ids'],rows[i^step]['ids'])) if a!=b]==idx
    extra=[]
    for lex,frame in [(1,0),(0,1),(1,1)]:
        extra.extend(make(g,*b,0,lex,frame)for g in range(G13)for b in product(range(2),repeat=4))
    names=[];dist=[];single=[]
    for r in rows[::4]:
        text=r['text'];pre=text.split(' What color')[0]
        names.append(row(pre+' The chosen object is the'))
        for v in ['Note: '+text,text.replace('. Inside ','. Note: Inside ').replace('. Outside ','. Note: Outside ')]:
            dist.append(row(v))
    for g in gs:
        for name in g['names']:
            for frame in ['Here is the {}. What color is it? The answer:','Here is the {}. Its usual color is:']:
                single.append(row(frame.format(name)))
    assert len({len(r['ids'])for r in dist})==1
    assert len({r['text'] for r in rows+extra})==M+6*E
    return dict(model=describe(tag),colors=read(prev/f'{tag}.json')['colors'],rows=rows,extra=extra,names=names,dist=dist,single=single,
      first=[[ids(w)[0] for w in g['names']] for g in gs])
if __name__=='__main__':
    check_write(R,6<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    gs=choose();write(R/'groups.json',gs)
    for tag in MODELS:
        doc=panel(tag,gs);write(R/(tag+'.json'),doc);print(tag,doc['rows'][0]['text'],len(doc['dist'][0]['ids']))

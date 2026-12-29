from p4749_sources import *
from collections import Counter,defaultdict
def pool():
    assert sha(case)==read(p30/'seal.json')[str(case.relative_to(ROOT))]
    used=set()
    def visit(x):
        if isinstance(x,dict):
            for v in x.values():visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
        elif isinstance(x,str):
            w=x.lower().split()
            if len(w)<60:
                for j in range(len(w)):
                    for l in range(1,min(7,len(w)-j)+1):used.add(' '.join(w[j:j+l]).strip('"\',;.:?'))
    sources=[f for f in sorted(P.glob('p47??/qwen.json'))if f.parent.name<'p4749']
    for f in sources:visit(read(f))
    clue=lambda n:any(w in n.lower()for w in vocab+['gold','violet','grey','lilac','rose','scarlet','cream','silver','crimson'])
    names=defaultdict(set);items=[]
    for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
        n=x['taxon']
        aliases=[s for s,u,l in json.loads(x['aliases']or'[]') if u=='common']
        for c in aliases:names[c.lower()].add(n)
        if not valid(n)or clue(n)or x['ok']!='True'or x['altConflict']!='False'or x['partConflict']!='False'or x['color']not in vocab[:11]or n.lower() in used:continue
        for c in aliases:
            if c.isascii()and not clue(c)and 2<len(c)<=38 and c.lower()not in used and c.lower()!=n.lower():
                items.append(dict(names=[n,c],id=i,g=n.split()[0],f=x['family'],color=x['color']));break
    items=[v for v in items if len(names[v['names'][1].lower()])==1]
    print(len(sources),len(items),len(set(v['g']for v in items)),Counter(v['color']for v in items))
    return items,sources
frames=[('Botanical record: ','\nFlower color (one word):'),('Specimen: ','\nTypical flower color in one word:')]
def build():
    items,sources=pool()
    write(R/'exposure.json',{str(f.relative_to(ROOT)):sha(f)for f in sources})
    pairs=[]
    for color in vocab[:11]:
        a=sorted([v for v in items if v['color']==color],key=lambda v:(v['f'],v['g'],v['id']))
        pairs.extend([a[j:j+2]for j in range(0,len(a)-1,2)])
    test=[v for pair in pairs for v in pair]
    seen={v['g']for v in test};train=[]
    for group in read(prev/'groups.json'):
        for v in group:
            if v['domain']=='plant'and v['names'][0].split()[0]not in seen:
                train.append(dict(names=v['names'],id=v['id'],g=v['names'][0].split()[0],f=v['family'],color=vocab[v['gold']]))
    train=train[:480]
    assert not {n.lower() for v in train for n in v['names']}&{n.lower()for v in test for n in v['names']}
    print(len(train),len(test),len(set(v['g']for v in train)&seen))
    write(R/'items.json',dict(train=train,test=test,templates=frames))
    for k,model in MODELS.items():
        tok=Tokenizer.from_file(str(model/'tokenizer.json'))
        cols=[tok.encode(' '+c,add_special_tokens=False).ids for c in vocab[:11]];assert all(len(v)==1 for v in cols)
        doc=dict(model=describe(k),cols=cols)
        for part,panel in [('train',train),('test',test)]:
            rows=[]
            for frame,(pre,post)in enumerate(frames[:1 if part=='train'else 2]):
                for i,v in enumerate(panel):
                    for form,name in enumerate(v['names']):
                        text=pre+name+post
                        t=tok.encode(text)
                        span=[j for j,(l,h) in enumerate(t.offsets)if h>len(pre)and l<len(pre)+len(name)]
                        tail=list(range(span[-1]+1,len(t.ids)-1))
                        assert span and tail
                        rows.append(dict(i=i,frame=frame,form=form,name=name,text=text,gold=vocab.index(v['color']),ids=t.ids,N=span,R=tail))
                assert len(set(tuple(r['ids'][r['R'][0]:])for r in rows if r['frame']==frame))==1
            print(k,part,len(rows),max(len(r['ids'])for r in rows),min(len(r['N'])for r in rows),sum(len(r['N'])==1 for r in rows))
            doc[part]=rows
        write(R/(k+'.json'),doc)
if __name__=='__main__':
    if 'seal' in sys.argv:
        files=[*src.glob('p4749*.py'),*R.glob('*.json'),R/'protocol.md',case,prev/'groups.json',old48/'final.json']
        assert not(R/'seal.json').exists() and len(read(R/'verified.json'))==416
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:build()


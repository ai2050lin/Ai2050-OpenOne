from p4766_sources import *
def qwen():
    rows=[];colors='white blue red yellow green pink black purple'.split()
    for o,name in enumerate('vase desk chair kite boat coat bag bike cup box hat guitar suitcase truck bench shirt'.split()):
        for a,x in enumerate(colors):
            for b,y in enumerate(colors):
                if a==b:continue
                for r in (0,1):
                    state=('previous','current')[r]
                    text=[f'The {name} used to be {x}. It is now {y}. Its {state} color is',
                          f'A {name} was {x} before being dyed {y}. Its {state} color is'][o%2]
                    rows.append(dict(text=text,family=name,task='given',form=o%2,role=r,answer=(x,y)[r],other=(y,x)[r],cluster=f'{a}-{b}'))
    for color,names in zip(colors,['snow milk chalk salt sugar cotton porcelain flour','sky sapphire blueberry ocean denim cobalt sea turquoise','tomato strawberry blood cherry ruby raspberry cranberry poppy','banana lemon butter corn sunflower gold pineapple canary','grass lime spinach broccoli emerald cucumber lettuce frog','flamingo pig shrimp salmon peach blossom grapefruit rose','coal charcoal soot ink crow raven asphalt obsidian','eggplant amethyst lavender plum grape lilac violet iris']):
        for name in names.split():
            for f,text in enumerate([f'The typical color of {name} is',f'In ordinary light, {name} is usually']):
                rows.append(dict(text=text,task='typical',family=name,answer=color,form=f))
    return rows
def glm():
    seen=set();front=set()
    for folder in (old,lastR,prior64,previous):
        for r in read(folder/'rows.json'):
            if type(r.get('source'))is int:seen.add(r['source'])
            s=r['text'];s=s.get('glm','')if isinstance(s,dict)else s
            front.add(' '.join(s.lower().split()[:5]))
    data=pq.read_table(mmlu,columns=['question','subject']).to_pylist()
    order=list(range(len(data)));random.Random(4766).shuffle(order)
    tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'));rows=[];used=set()
    for index in order:
        if index in seen:continue
        w=data[index]['question'].split();prefix=' '.join(w[:5]).lower()
        if len(w)<6 or prefix in front:continue
        cuts=[]
        for j in range(5,min(12,len(w))):
            x=' '.join(w[:j])
            if not re.fullmatch("[a-zA-Z0-9 ,'.?-]+",x)or not re.fullmatch('[A-Za-z]+',w[j]):continue
            seq=tk.encode(x).ids
            if len(seq)>15 or tk.encode(x+' '+w[j]).ids[:len(seq)]!=seq or x in used:continue
            pref=w[j-1].lower()
            rank=0 if pref in ('would','should','will','can','must','could','may','not','has','have','was','had','been','most','likely','between','which','who','following','are')else 1 if pref in ('a','an','the','is','that','their','his','her','to')else 2
            cuts.append((rank,abs(len(seq)-10),j,x))
        if not cuts:continue
        front.add(prefix)
        for _,_,j,x in sorted(cuts)[:2]:
            if x in used:continue
            used.add(x);rows.append(dict(task='natural',text=x,answer=w[j],family=str(index),source=index,subject=data[index]['subject']))
            if len(rows)>=7680:return rows
    choices=pq.read_table(mmlu,columns=['choices']).to_pylist()
    for index in order:
        if index in seen:continue
        for line in choices[index]['choices']:
            w=line.split();prefix=' '.join(w[:5]).lower()
            if len(w)<6 or prefix in front:continue
            cuts=[]
            for j in range(5,min(11,len(w))):
                x=' '.join(w[:j])
                if not re.fullmatch("[a-zA-Z0-9 ,'.?-]+",x)or not w[j].isalpha() or x in used:continue
                seq=tk.encode(x).ids
                if len(seq)>15 or tk.encode(x+' '+w[j]).ids[:len(seq)]!=seq:continue
                cuts.append((w[j-1].lower() not in ('would','should','can','will','must','may','has','have','are','is','was','to','the'),abs(len(seq)-9),j,x))
            if not cuts:continue
            _,_,j,x=min(cuts)
            front.add(prefix);used.add(x);rows.append(dict(task='natural',text=x,answer=w[j],family=str(index),source=index,subject=data[index]['subject'],option=True))
            if len(rows)>=6656:return rows
    return rows
def encode(k,rows):
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'));doc=read(previous/f'{k}.json')
    seq=[];ref=[];other=[]
    for r in rows:
        s=r['text'];v=tk.encode(s).ids;seq.append(v)
        def tok(w):
            if not w:return -1
            rr=tk.encode(s+' '+w).ids
            assert rr[:len(v)]==v and (k=='glm'or len(rr)==len(v)+1)
            return rr[len(v)]
        ref.append(tok(r['answer']));other.append(tok(r.get('other')))
    assert len(set(map(tuple,seq)))==len(rows)
    doc.update(seq=seq,ref=ref,literal=other,cols=[[seq[0][-1]]])
    if k=='qwen':doc['arms'].append('matched')
    print(k,len(rows),max(map(len,seq)),len(set(r['family']for r in rows)))
    write(R/f'{k}.json',doc);write(R/f'{k}_rows.json',rows)
def match(rows,doc,top,prob):
    if rows[0]['task']!='natural':return dict(pairs={})
    pools=defaultdict(lambda:[[],[]])
    for i,s in enumerate(doc['seq']):pools[(len(s),s[-1],int(top[i]))][int(top[i]!=doc['ref'][i])].append(i)
    tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    edges=[]
    for (_,_,tid),(u,v)in pools.items():
        word=tk.decode([tid]).strip().lower()
        if not word.isalpha() or word in ('a','an','the'):continue
        for i in u:
            for j in v:
                diff=abs(float(prob[i])-float(prob[j]))
                if diff<=.05 and rows[i]['source']!=rows[j]['source']:edges.append((diff,i,j))
    used=set();pairs=[]
    for _,i,j in sorted(edges):
        ids={rows[i]['source'],rows[j]['source']}
        if used.isdisjoint(ids):pairs.append([i,j]);used.update(ids)
    return dict(pairs=dict(nonArticle=pairs))
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not (R/'seal.json').exists()and (R/'verified.json').exists()
        fs=[src/'p4766_sources.py',src/'p4766_run.py',Path(__file__),R/'protocol.md',R/'verified.json',*(R/f'{k}{s}.json'for k in ['qwen','glm']for s in ['','_rows']),*(ROOT/f for f in read(previous/'seal.json') if f.endswith('.py'))]
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:
        encode('qwen',qwen());encode('glm',glm())

from p4764_sources import *
from collections import defaultdict
import pyarrow.parquet as pq
NOBJ=160
NW=320
NS=384
N=NOBJ*15+NW*6+NS*2
def build():
    rng=random.Random(4764)
    tok={k:Tokenizer.from_file(str(f/'tokenizer.json'))for k,f in MODELS.items()}
    prev=read(lastR/'rows.json');first=read(old/'rows.json')
    seen={r['family'].lower()for r in prev}|{r.get('name','').lower()for r in first}
    boxes=defaultdict(list);rows=[]
    for r in read(P/'p4752'/'rows.json'):
        if r['sid'].startswith('core/')and r['name'].lower()not in seen and r['name']not in boxes[r['cl']]:boxes[r['cl']].append(r['name'])
    def put(fam,task,text,ref=None,**kw):
        rows.append(dict(family=fam,task=task,text=text,answer=ref,**kw))
    colors=['white','yellow','pink','blue']
    for c,(cl,items) in enumerate(sorted(boxes.items())):
        for i,name in enumerate(rng.sample(items,5)):
            seen.add(name.lower());a=5*c+i;x=colors[a%4];y=colors[(a%4+1+(a//4)%3)%4]
            fam='obj/'+name
            for order in [0,1]:
                for cond,(ob,lb) in enumerate([(x,x),(x,y),(y,x)]):
                    parts=[f'The {name} is {ob}.',f'The label is {lb}.']
                    if order:parts.reverse()
                    for role,ans in [('object',ob),('label',lb)]:
                        line=' '.join(parts)+f" The {role}'s color is"
                        put(fam,role,line,ans,cl=cl,order=order,setting=cond,ob=ob,lb=lb)
            put(fam,'plain',f'In nature, the typical color of the {name} is',cl=cl)
            for hint in [x,y]:put(fam,'implicit',f'The {name} has a {hint} tag. Its usual color is',cl=cl,lb=hint)
    assert len(rows)==15*NOBJ
    exclude={r['source']for r in first+prev if isinstance(r['source'],int)}
    prefixes={' '.join(r['text'].lower().split()[:5]) for r in first}|{' '.join(r['text']['qwen'].lower().split()[:5]) for r in prev}
    raw=pq.read_table(mmlu,columns=['subject','question']).to_pylist()
    idx=list(range(len(raw)));rng.shuffle(idx);words=[];texts=[]
    for i in idx:
        if i in exclude:continue
        w=raw[i]['question'].split();prefix=' '.join(w[:5]).lower()
        if prefix in prefixes:continue
        if len(texts)<NS and len(w)>=12:
            j=rng.randint(6,10);p=' '.join(w[:j])
            if re.fullmatch("[A-Za-z,0-9 '’\\-]+",p)and re.fullmatch('[a-zA-Z]+',w[j]) and all(len(t.encode('Text: '+p).ids)<=18 for t in tok.values()):
                texts.append((i,p,w[j]));prefixes.add(prefix);continue
        if len(words)<NW:
            for word in w:
                if word in seen or not re.fullmatch('[a-z]{5,13}',word):continue
                if not all(2<=len(t.encode(' is '+word).ids)-len(t.encode(' is').ids)<=4 for t in tok.values()):continue
                words.append((i,word));seen.add(word);break
        if len(words)==NW and len(texts)==NS:break
    print('words and stems',len(words),len(texts))
    for i,word in words:
        for t,end in enumerate(['The word is','The answer is','Response:']):
            for cmd in ['Copy','Define']:
                put('lex/'+word,cmd,f'{cmd} this word: {word}. '+end,word if cmd=='Copy'else None,template=t,source=i)
    for i,p,w in texts:
        for tag in ['Text','Note']:put('stem/'+str(i),tag,tag+': '+p,w,source=i)
    assert len(rows)==N==len({r['text']for r in rows})
    write(R/'rows.json',rows)
    for k,t in tok.items():
        prevdoc=read(lastR/f'{k}.json');spec=read(lastR/k/'freeze.json')
        seq=[];ref=[];literal=[]
        for i,r in enumerate(rows):
            line=r['text'];ids=t.encode(line).ids;seq.append(ids)
            def nextid(word):
                if not word:return -1
                full=t.encode(line+' '+word).ids
                assert full[:len(ids)]==ids and len(full)>len(ids),(i,word,k)
                return full[len(ids)]
            ref.append(nextid(r['answer']))
            literal.append(nextid(r['family'][4:])if r['task']in ['Copy','Define']else nextid(r.get('lb')))
        print(k,len(seq),max(map(len,seq)),len(set(map(tuple,seq))),spec['selected'])
        assert len(set(map(tuple,seq)))==N
        arms='clean replay off ctrl early late'.split() if k!='qwen' else 'clean replay off ctrl u0 u1 u2 heads headsCtrl mlps mlpsCtrl both bothCtrl restore alt gate up ctrlUp headUp mlpUp'.split()
        write(R/f'{k}.json',dict(model=prevdoc['model'],seq=seq,ref=ref,literal=literal,cols=[[seq[0][-1]]],target=prevdoc['target'],ctrl=prevdoc['ctrl'],arms=arms,selected=spec['selected'],control=spec['control']))
if __name__=='__main__':
    if 'seal'in sys.argv:
        fs=[*src.glob('p4764*.py'),*R.glob('*.json'),R/'protocol.md',src/'p4763_run.py',src/'p4763_panel.py',*(ROOT/f for f in read(lastR/'seal.json')if f.endswith('.py'))]
        assert not (R/'seal.json').exists()and (R/'verified.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:build()

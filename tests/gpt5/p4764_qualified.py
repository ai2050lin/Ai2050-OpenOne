"""Fixed new wording, disjoint 180 names. Require both natural winners to be correct."""
from p4764_extra import wordlist,mainR
from p4764_panel import *
R=mainR/'qualified'
def match(rows,doc,top,prob):
    candidates=defaultdict(list)
    for a in range(0,len(rows),2):
        b=a+1;x,y=doc['seq'][a],doc['seq'][b]
        gap=abs(float(prob[a])-float(prob[b]))
        if len(x)==len(y)and x[-1]==y[-1]and gap<=.05 and top[a]==top[b]==doc['ref'][a]==doc['ref'][b]:
            candidates[rows[a]['family']].append((gap,a,b))
    return dict(pairs=dict(conflict=[list(min(v)[1:])for v in candidates.values()]),baselineAgreement=[])
def build():
    check_write(mainR,10<<30)
    taken={r['name'].casefold()for r in read(P/'p4752'/'rows.json') if 'name'in r}
    taken.update(r['family'].casefold()for r in read(lastR/'rows.json'))
    for f in [mainR,mainR/'extension']:taken.update(r['family'].split('/',1)[-1].casefold() for r in read(f/'rows.json'))
    names=sorted({name.replace('-',' ')for name in wordlist.split() if name!='aquarium-scope'}-taken)
    assert len(names)==180
    random.Random(4764).shuffle(names)
    rows=[];colors=['white','yellow','pink','blue']
    for i,name in enumerate(names):
        x=colors[i%4];y=colors[(i+1+i//4%3)%4]
        for fmt in [0,1]:
            for rev in [0,1]:
                for role,other in [('object','label'),('label','object')]:
                    parts=[f'The {role} is {x}.',f'The {other} is {y}.']
                    if rev:parts.reverse()
                    end=f'The color of the {role} is' if fmt==0 else f"The {role}'s color is"
                    line=f'Item: {name}. '+ ' '.join(parts)+' '+end
                    rows.append(dict(text=line,family='qualified/'+name,task=role,answer=x,order=rev,template=fmt))
    doc=read(mainR/'qwen.json');tk=Tokenizer.from_file(str(MODELS['qwen']/'tokenizer.json'))
    seq=[tk.encode(r['text']).ids for r in rows]
    ref=[]
    for i,r in enumerate(rows):
        v=tk.encode(r['text']+' '+r['answer']).ids
        assert v[:-1]==seq[i];ref.append(v[-1])
    assert all(len(seq[i])==len(seq[i+1])and seq[i][-1]==seq[i+1][-1]for i in range(0,len(rows),2))
    doc.update(seq=seq,ref=ref,literal=[-1]*len(rows),cols=[[seq[0][-1]]])
    assert not(R/'seal.json').exists()
    write(R/'rows.json',rows);write(R/'qwen.json',doc)
    write(R/'retry.json',read(mainR/'retry.json'))
    fs=[R/'qwen.json',R/'rows.json',R/'protocol.md',R/'retry.json',Path(__file__),src/'p4764_extra.py',mainR/'seal.json',mainR/'verified.json']
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    print(len(rows),sha(R/'seal.json'))
if __name__=='__main__':
    if 'build'in sys.argv:build()
    elif 'run'in sys.argv:
        import p4764_retry as runner
        runner.R=R;runner.match=match;runner.N=len(read(R/'rows.json'))
        runner.go('qwen')

"""P4732. Object-blocked natural prompts, predeclared route cuts."""
from p4730_panel import *
old=R
R=P/'p4732'
src=P.parent
facts=[P/'p4686'/f'qwen_{k}.json' for k in ('dev','test')]
hist=P/'p4454/local/questions.json'
frames=[
('Consider the following fresh food at its usual eating stage. Give the typical color of the requested part in one English word.\nFood:\n','\nPart:\n','\nThe answer is "',('skin','flesh')),
('One word for the typical color.\nFood: ','\nPart: ','\nColor: "',('outside','inside')),
('Identify the usual color of this food part.\nItem: ','\nSection: ','\nAnswer: "',('exterior','interior')),
('Describe the color in one word.\nFood: ','\nPart: ','\nThe color is "',('outer surface','edible interior')),
('At eating ripeness, consider the following item.\n','\nWhich color best describes its ','? Reply with one word: "',('outside','inside')),
('Food reference entry\nName: ','\nTypical color of the ',' (one word): "',('outer surface','edible interior'))]
def panel(tag):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    cols=[tok.encode(w,add_special_tokens=False).ids for w in vocab[:11]]
    assert all(len(a)==1 for a in cols)
    rows=[]
    def emit(name,part,frame,gold,split,obj,role,pieces):
        a,b,c=pieces
        text=a+name+b+part+c
        enc=tok.encode(text)
        def span(i,j):
            v=[k for k,(l,r) in enumerate(enc.offsets) if l<j and r>i]
            assert v==list(range(v[0],v[-1]+1))
            return v
        n=span(len(a),len(a+name));r=span(len(a+name+b),len(text)-len(c))
        assert r[-1]<len(enc.ids)-1
        rows.append(dict(text=text,ids=enc.ids,name=name,part=part,frame=frame,gold=gold,split=split,obj=obj,role=role,N=n,R=r))
    for i,f in enumerate(facts):
        obj=read(f)
        for j,row in enumerate(obj[::8]):
            name=row['object']
            if 'Granny Smith' in name:continue
            for k,(a,b,c,parts) in enumerate(frames):
                if (not i and k>=4)or(i and k in [2,3]):continue
                for role,part in enumerate(parts):emit(name,part,k,obj[8*j+role]['source'],'train' if i==0 else 'new' if k>=4 else 'old',100*i+j,role,(a,b,c))
    for k,parts in enumerate([frames[0][-1],frames[3][-1]]):
        for role,part in enumerate(parts):
            emit('Granny Smith apple',part,k,[4,9][role],'anchor',200,role,frames[0][:3])
    if tag=='qwen':
        h={r['text']:r['ids']for r in read(hist)['cases']}
        for r in rows[-4:]:assert r['ids']==h[r['text']]
    for j,v in enumerate(sorted(read(old/'screen.json'),key=lambda a:key('4732'+a['n']))[:80]):
        emit(v['n'],'flowers',6,vocab.index(v['gold']),'flower',300+j,0,('Plant: ','\nTypical color of the ','. One word: "'))
    print(tag,collections.Counter(r['split'] for r in rows),max(len(r['ids'])for r in rows),rows[-83],cols)
    return dict(rows=rows,cols=cols,model=describe(tag))
if __name__=='__main__':
    check_write(R,10<<30)
    assert not (R/'seal.json').exists()
    for tag in MODELS:write(R/f'{tag}.json',panel(tag))
    if 'seal' in sys.argv:
        files=[*facts,hist,old/'screen.json',*src.glob('p4732*.py'),R/'protocol.md',*R.glob('*.json')]
        files.extend(ROOT/f for f in read(old/'seal.json') if f.endswith('.py'))
        files.extend(src/n for n in ['p4609_stream.py','p4612_base.py','p4667_run.py','p4730_panel.py','p4730_run.py'])
        for m in MODELS.values():
            files.extend(m/p for p in ['tokenizer.json','config.json','model.safetensors.index.json'])
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in files})

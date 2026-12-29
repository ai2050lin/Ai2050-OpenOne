from p4717_panel import *
p17=R
R=P/'p4718'
def groups18():
    prev=read(p16/'groups.json')
    g=prev[80:160]+[['powder','slate'],['lipstick','almond'],['squid','lamb'],['quartz','turtle']]
    assert len(set(sum(g,[])))==168
    assert not set(sum(g,[]))&set(sum(read(p17/'groups.json'),[]))
    assert not set(sum(g[-4:],[]))&set(sum(prev+read(p15/'groups.json'),[]))
    return g
def doc18(tag):
    g=groups18()
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    prev=read(p17/f'{tag}.json')
    assert prev['model']==describe(tag)
    rows=[];aux=[]
    token=lambda w:tok.encode(' '+w,add_special_tokens=False).ids
    for j in range(3):
        for i,pair in enumerate(g if not j else g[:N]):
            for rev in range(2 if i<N else 1):
                a,b=pair[::1-2*rev]
                for q,w in enumerate([a,b]):
                    prefix=f'Item A: {a}. Item B: {b}.' if j<2 else f'First item: {a}. Second item: {b}.'
                    cue='item '+'AB'[q] if not j else 'the '+w
                    text=prefix+' The normal color of '+cue+' is'
                    ids=tok.encode(text).ids
                    assert len(ids)==17+dict(qwen=0,glm=2,llama=1)[tag]
                    assert [ids[-14]]==token(a) and [ids[-9]]==token(b)
                    if j:assert [ids[-2]]==token(w)
                    if q:assert [k-len(ids) for k,(x,y) in enumerate(zip(ids,rows[-1]['ids'])) if x!=y]==[-2]
                    rows.append(dict(text=text,ids=ids,i=i,q=q,rev=rev,frame=j))
    for pair in g[:N]:
        for w in pair:
            for adj in ['typical','usual']:
                text=f'The {adj} color of the {w} is'
                aux.append(dict(text=text,ids=tok.encode(text).ids))
    assert len(rows)==968
    return dict(rows=rows,aux=aux,train=prev['rows'][:344],colors=prev['colors'],model=prev['model'])
if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    old.verify(p17/'final.json');old.verify(p17/'seal.json');old.verify(P/'p4697/snapshots.json')
    write(R/'groups.json',groups18())
    for tag in MODELS:
        d=doc18(tag);write(R/f'{tag}.json',d);print(tag,d['rows'][0])

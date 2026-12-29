"""P4733 fixed panels, blocked by object, name, template and reference."""
from p4732_panel import *
prev=R
R=P/'p4733'
food=P/'p4687/qwen_test.json'
plants=old/'pairs.json'
def make(tag):
    rows=[];m=MODELS[tag]
    tok=Tokenizer.from_file(str(m/'tokenizer.json'))
    train=read(prev/f'{tag}.json')
    def add(name,part,domain,group,side,alias,label,kind):
        if domain=='food':a,b,c='In the produce guide, fill in one typical color.\nItem: ','\nRequested part: ','\nColor word: "'
        else:a,b,c='Botanical record.\nSpecies: ','\nTypical color of its ',' in one word: "'
        text=a+name+b+part+c
        enc=tok.encode(text)
        def span(a,b):
            return [j for j,(l,r) in enumerate(enc.offsets)if l<b and r>a]
        N=span(len(a),len(a+name));Q=span(len(a+name+b),len(text)-len(c))
        assert N and Q and max(N)<min(Q)and Q[-1]<len(enc.ids)-1
        rows.append(dict(name=name,part=part,split=domain,group=group,side=side,alias=alias,kind=kind,gold=label,ids=enc.ids,N=N,R=Q,text=text))
    for i,pair in enumerate(p for p in read(plants) if not p['diff']):
        assert len({v['gold'] for v in pair['pair']})==1
        for k in range(2):
            for j,x in enumerate(pair['pair']):
                add(x[['n','alias'][k]],'flowers','plant',i,j,k,vocab.index(x['gold']),pair['genus'])
    f=read(food)
    assert len(rows)==800
    for i in range(64):
        for k in range(2):
            for j,part in enumerate(['skin','flesh']):
                v=next(r for r in f if r['group']==i and r['role']==j and r['version']==k and r['frame']==0)
                add(v['name'],part,'food',i,j,k,v['source'],v['kind'])
    for j,r in enumerate(train['rows'][632:636]):
        assert r['split']=='anchor'
        rows.append(dict(r,group=64,alias=j//2,side=j%2,kind='history'))
    assert len(set(r['text']for r in rows))==len(rows)
    # independently predict each member, form relative contrasts afterwards.
    for i,r in enumerate(rows):
        def words(v):return set(v['ids'][j] for j in v['N'])
        r['overlap']=bool(words(r)&words(rows[i^2]))
    print(tag,len(rows),max(len(r['ids'])for r in rows),sum(not r['overlap'] for r in rows[:800]))
    return dict(model=describe(tag),rows=rows,cols=train['cols'],train=train['rows'][:256])
if __name__=='__main__':
    check_write(R,6<<30)
    assert not (R/'seal.json').exists()
    files=[food,plants]
    rec=read(prev/'final.json')['sha256']
    for tag in MODELS:
        for f in [prev/f'{tag}.json',prev/tag/'discover.npz',prev/tag/'train.npz',prev/tag/'scores.npz']:
            assert sha(f)==rec[str(f.relative_to(ROOT))];files.append(f)
        write(R/f'{tag}.json',make(tag))
    if 'seal' in sys.argv:
        assert read(R/'verified.json')==read(prev/'verified.json')
        files+=[R/'protocol.md',*R.glob('*.json'),*src.glob('p4733*.py')]
        files.extend(ROOT/p for p in read(prev/'seal.json')if p.endswith('.py'))
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in files})

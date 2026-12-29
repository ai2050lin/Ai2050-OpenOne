"""Offline P4743. Four distinct same-label objects, two names and two held-out prompt families."""
from p4742_panel import *
from collections import defaultdict
old=R;R=P/'p4743';p30=P/'p4730'
def groups():
    rng=np.random.default_rng(4743)
    base=read(old/'qwen.json')['rows']
    avoid={r['name'].casefold()for r in base}
    tokens=[Tokenizer.from_file(str(v/'tokenizer.json'))for v in MODELS.values()]
    def lens(x):return [len(tok.encode(' '+s,add_special_tokens=False).ids)for tok in tokens for s in x['names']]
    def pack(items,count):
        for x in items:x['len']=lens(x)
        items.sort(key=lambda x:(-x['score'],rng.random()))
        out=[]
        while items and len(out)<count:
            a=items.pop(0)
            pool=[b for b in items if b['gold']==a['gold']]
            if len(pool)<3:continue
            def cost(b):
                return (abs(a['score']-b['score'])if a['score']==3 else 0,a['sub']!=b['sub'],a['family']!=b['family'],
                        sum(abs(i-j)for i,j in zip(a['len'],b['len'])),abs(a['score']-b['score']))
            g=sorted(pool,key=cost)[:3]
            for x in g:items.remove(x)
            out.append([a]+g)
        return out
    daily=[]
    for r in read(objects):
        if r['domain']!='object' or any(c in r['names'][0].lower()for c in vocab[:11])or set('红黄绿白黑紫蓝灰橙粉棕')&set(r['names'][1]):continue
        daily.append(dict(names=r['names'],id=r['id'],family=r['family'],sub=r['family'],gold=r['gold'],score=0,domain='object'))
    a=pack(daily,96)
    q=sum(np.load(p30/tag/'qualify.npz')['passed'].astype(int)for tag in MODELS)
    plant=[]
    for i,r in enumerate(read(p30/'screen.json')):
        names=[r['n'],r['alias']]
        if any(n.casefold()in avoid for n in names):continue
        plant.append(dict(names=names,id=r['id'],family=r['family'],sub=r['n'].split()[0],gold=vocab.index(r['gold']),score=int(q[i]),domain='plant'))
    b=pack(plant,272);g=a+b
    print(len(a),len(b),Counter(tuple(x['score'] for x in group)for group in b).most_common(4))
    assert len(g)==368 and len({x['id']for group in g for x in group})==1472
    assert len({v.casefold()for group in g for x in group for v in x['names']})==2944
    return g
def build(tag,g):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    rows=[]
    for ix,group in enumerate(g):
        for obj,x in enumerate(group):
            role='object'if x['domain']=='object'else 'flower'
            for form,n in enumerate(x['names']):
                for frame,(a,b,c)in enumerate([('Name: ','\nTypical ',' color: "'),('For ', ', the usual hue of this ',' is "')]):
                    text=a+n+b+role+c
                    enc=tok.encode(text)
                    def span(i,j):return [k for k,(l,r)in enumerate(enc.offsets)if r>i and l<j]
                    N=span(len(a),len(a+n));roleids=span(len(a+n+b),len(a+n+b+role))
                    assert N and roleids and N[-1]<roleids[0]<len(enc.ids)-1
                    rows.append(dict(group=ix,obj=obj,form=form,frame=frame,name=n,text=text,N=N,R=roleids,ids=enc.ids,
                                     domain=x['domain'],family=x['family'],gold=x['gold'],id=x['id']))
    print(tag,len(rows),max(len(x['ids'])for x in rows),rows[0])
    prior=read(old/f'{tag}.json');assert prior['model']==describe(tag)
    write(R/f'{tag}.json',dict(rows=rows,model=prior['model'],cols=prior['cols']))
if __name__=='__main__':
    assert not(R/'seal.json').exists();check_write(R,12<<30)
    g=groups();write(R/'groups.json',g)
    for tag in MODELS:build(tag,g)
    if 'seal'in sys.argv:
        h={}
        for folder in [p30,old]:
            meta=read(folder/'final.json')
            for key,v in meta.get('sha256',meta).items():
                if Path(key).name in ['screen.json','qualify.npz','early.npz','scores.npz','arms.json','qwen.json','glm.json','llama.json','verified.json']or key.endswith('.py'):
                    assert sha(ROOT/key)==v,key
                    h[key]=v
        for key,v in read(old/'seal.json').items():
            if key.endswith('.py') or ROOT/key==objects:
                assert sha(ROOT/key)==v
                h[key]=v
        assert read(old/'verified.json')==read(R/'verified.json')
        for f in [*src.glob('p4743*.py'),*R.glob('*.json'),R/'protocol.md']:h[str(f.relative_to(ROOT))]=sha(f)
        write(R/'seal.json',h)

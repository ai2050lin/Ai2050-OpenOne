"""P4744: regrouped four-way contrasts, new template per group."""
from p4743_panel import *
old43=R;R=P/'p4744'
def group44():
    rng=np.random.default_rng(4744)
    gs=read(old43/'groups.json')
    gold=np.array([x['gold']for g in gs for x in g])
    passes=[];damage=[]
    for t in MODELS:
        L=dict(zip(read(old43/t/'arms.json'),np.load(old43/t/'scores.npz')['logits'].argmax(-1)))
        hit=L['free_own'].reshape(-1,4)==gold[:,None]
        passes.append(hit.all(1));damage.append((hit & (L['free_omit']!=L['free_own']).reshape(-1,4)).any(1))
    olditems=[dict(x,prior=int(sum(z[j]for z in passes)),hurt=int(sum(z[j]for z in damage)),old=j//4)for j,x in enumerate(x for g in gs for x in g)]
    known={n.casefold()for x in olditems for n in x['names']}
    scores=sum(np.load(p30/t/'qualify.npz')['passed'].astype(int)for t in MODELS)
    new=[]
    for j,x in enumerate(read(p30/'screen.json')):
        names=[x['n'],x['alias']]
        if not any(n.casefold()in known for n in names):
            new.append(dict(names=names,id=x['id'],family=x['family'],sub=x['n'].split()[0],domain='plant',gold=vocab.index(x['gold']),prior=int(scores[j]),old=-1,hurt=0))
    def pack(pool,count):
        groups=[]
        pool.sort(key=lambda x:(-x['prior'],-x['hurt'],rng.random()))
        while pool and len(groups)<count:
            a=pool.pop(0)
            same=[x for x in pool if x['gold']==a['gold']]
            if len(same)<3:continue
            g=[a]
            while len(g)<4:
                prev=g[-1]if len(g)%2 else a
                def cost(x):
                    return (abs(x['prior']-a['prior']),x['old']>=0 and x['old'] in [y['old']for y in g],
                            prev['sub']!=x['sub'],prev['family']!=x['family'],abs(prev['hurt']-x['hurt']),
                            sum(abs(len(v)-len(w))for v,w in zip(x['names'],prev['names'])))
                b=min(same,key=cost);g.append(b);same.remove(b);pool.remove(b)
            groups.append(g)
        rng.shuffle(groups)
        return groups
    # Retain separate never-in-4743 stratum. Fill daily leftovers via P4671.
    pool=[v for v in olditems if v['domain']=='object']
    for x in read(objects):
        if x['domain']!='object' or any(n.casefold()in known for n in x['names']):continue
        if any(c in x['names'][0].lower()for c in vocab[:11]) or set('红黄绿白黑紫蓝灰橙粉棕')&set(x['names'][1]):continue
        pool.append(dict(names=x['names'],id=x['id'],gold=x['gold'],family=x['family'],domain='object',sub=x['family'],old=-1,hurt=0,prior=-1))
    bins=[pack(pool,96),pack([v for v in olditems if v['domain']=='plant'],224),pack(new,96)]
    print([len(b)for b in bins],[sum(all(x['prior']==3 for x in g)for g in b)for b in bins])
    g=sum(bins,[])
    assert len(g)==416 and len({x['id']for a in g for x in a})==1664
    assert len({n.casefold()for a in g for x in a for n in x['names']})==3328
    return g
def make44(t,g):
    rows=[];tok=Tokenizer.from_file(str(MODELS[t]/'tokenizer.json'))
    for j,items in enumerate(g):
        for u,x in enumerate(items):
            role='flower'if x['domain']=='plant'else 'object'
            for f,n in enumerate(x['names']):
                a,b,c=[('Item: ','\nUsual ',' color: "'),('Subject: ','\nThe typical color of this ',' is "')][j%2]
                s=a+n+b+role+c;enc=tok.encode(s)
                def span(l,r):return [i for i,(y,z)in enumerate(enc.offsets)if l<z and r>y]
                N=span(len(a),len(a+n));pos=span(len(a+n+b),len(a+n+b+role))
                assert N and pos and N[-1]<pos[0]<len(enc.ids)-1
                rows.append(dict(group=j,obj=u,form=f,frame=j%2,name=n,text=s,N=N,R=pos,ids=enc.ids,
                                 domain=x['domain'],family=x['family'],gold=x['gold'],id=x['id']))
    assert all(len({tuple(x['ids'])for x in rows[j:j+8]})==8 for j in range(0,len(rows),8))
    prev=read(old43/f'{t}.json')
    assert describe(t)==prev['model']
    print(t,len(rows),max(len(x['ids'])for x in rows),rows[0])
    write(R/f'{t}.json',dict(rows=rows,cols=prev['cols'],model=prev['model']))
if __name__=='__main__':
    check_write(R,10<<30);assert not (R/'seal.json').exists()
    g=group44();write(R/'groups.json',g)
    for t in MODELS:make44(t,g)
    if 'seal'in sys.argv:
        h={}
        for k,v in {**read(old43/'seal.json'),**read(old43/'final.json')['sha256']}.items():
            if k.endswith('.py') or (ROOT/k) in [objects,p30/'screen.json'] or k.endswith('qualify.npz') or ('p4743\\' in k and Path(k).name in ['early.npz','arms.json','scores.npz','groups.json','qwen.json','glm.json','llama.json','verified.json']):
                assert sha(ROOT/k)==v,k
                h[k]=v
        assert read(R/'verified.json')==read(old43/'verified.json')
        for p in [*src.glob('p4744*.py'),*R.glob('*.json'),R/'protocol.md']:h[str(p.relative_to(ROOT))]=sha(p)
        write(R/'seal.json',h)

"""P4742. Cross-name matched pairs, object and botanical domains."""
from p4741_panel import *
from pathlib import Path
old41=R;R=P/'p4742';plants=P/'p4730/pairs.json'
def pairs():
    rng=np.random.default_rng(4742)
    a=[x for x in read(objects) if x['domain']=='object' and not any(k in x['names'][0].lower() for k in vocab[:11]) and not set('红黄绿白黑紫蓝灰橙粉棕')&set(x['names'][1])]
    pool=[];left=[]
    for f,g in sorted(set((x['family'],x['gold'])for x in a)):
        u=[x for x in a if (x['family'],x['gold'])==(f,g)]
        rng.shuffle(u)
        if len(u)%2:left.append(u.pop())
        pool.extend([u[j:j+2]for j in range(0,len(u),2)])
    rng.shuffle(pool)
    for g in range(11):
        u=[x for x in left if x['gold']==g]
        rng.shuffle(u)
        pool.extend([u[j:j+2]for j in range(0,len(u)-1,2)])
    print('eligible',len(pool))
    pool=pool[:192]
    for a in read(plants):
        if not a['diff']:
            pool.append([dict(names=[x['n'],x['alias']],id=x['id'],family=x['family'],gold=vocab.index(x['gold']),domain='plant')for x in a['pair']])
    print(len(pool),Counter(g[0]['domain'] for g in pool))
    return pool
def make(tag,pool):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    rows=[]
    for j,pair in enumerate(pool):
        for u,x in enumerate(pair):
            for v,n in enumerate(x['names']):
                role='flower' if x['domain']=='plant' else 'object'
                for f,(a,b,c)in enumerate([('Subject: ','\nDescribe the usual color of this ',' in one word. Answer: "'),('Description for ','. What hue is most typical for this ','? Answer: "')]):
                    s=a+n+b+role+c;enc=tok.encode(s)
                    def span(l,r):return [i for i,(y,z)in enumerate(enc.offsets)if l<z and r>y]
                    N=span(len(a),len(a+n));roleids=span(len(a+n+b),len(s)-len(c))
                    assert N and roleids and N[-1]<roleids[0]<len(enc.ids)-1
                    rows.append(dict(pair=j,entity=u,form=v,frame=f,name=n,text=s,ids=enc.ids,N=N,R=roleids,domain=x['domain'],gold=x['gold'],family=x['family'],id=x['id']))
    assert all(r['gold']==rows[i^4]['gold'] for i,r in enumerate(rows))
    blocked={x['name'].casefold() for x in rows}
    base=read(old41/(tag+'.json'))
    train=[i for i,x in enumerate(base['rows'])if x['name'].casefold()not in blocked and not i%2]
    print(tag,len(rows),len(train),max(len(x['ids']) for x in rows))
    return dict(rows=rows,model=describe(tag),train=train,cols=base['cols'])
if __name__=='__main__':
    check_write(R,10<<30);assert not (R/'seal.json').exists()
    pool=pairs()
    for k in MODELS:write(R/(k+'.json'),make(k,pool))
    if 'seal' in sys.argv:
        h={}
        for base,p,key in [(objects.parent,objects,'files'),(plants.parent,plants,None)]:
            meta=read(base/'final.json')
            if key:meta=meta[key]
            rel=p.relative_to(ROOT);v=sha(p)
            assert v==meta.get(str(rel),meta.get(rel.as_posix()))
            h[str(rel)]=v
        for k,v in {**read(old41/'seal.json'),**read(old41/'final.json')['sha256']}.items():
            if k.endswith('.py') or ('p4741\\'in k and Path(k).name in ['early.npz','scores.npz','arms.json','map.npz','qwen.json','glm.json','llama.json']):
                assert sha(ROOT/k)==v,k
                h[k]=v
        assert read(R/'verified.json')==read(old41/'verified.json')
        for p in [*R.glob('*.json'),R/'protocol.md',*src.glob('p4742*.py')]:
            h[str(p.relative_to(ROOT))]=sha(p)
        write(R/'seal.json',h)

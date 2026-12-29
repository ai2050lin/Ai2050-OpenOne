"""Freeze disjoint same-colour matched tetrads, and all pair-to-unique-row maps."""
from p4727_panel import *
prev27=R
R=P/'p4728'
pairs4=[[0,1],[2,3],[0,3],[2,1]]
def selection():
    seen=[u for j in range(4722,4728)for p in read(P/f'p{j}/pairs.json')for u in p['pair']]+read(prev27/'extra.json')
    omit={s.lower()for u in seen for s in [u['n'],u.get('alias')]if s}
    pool=collections.defaultdict(list);cnt=collections.Counter()
    clue=lambda n:any(w in n.lower()for w in vocab+['gold','violet','grey','lilac','rose','scarlet','cream','autumn','silver','crimson'])
    for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
        n=x['taxon']
        if not valid(n)or clue(n)or x['ok']!='True'or x['altConflict']!='False'or x['partConflict']!='False'or x['color']not in colors or x['family']in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae'):continue
        c=next((s for s,u,l in json.loads(x['aliases']) if u=='common' and s.isascii() and not clue(s)and 2<len(s)<=38),None)
        if not c:continue
        cnt[c.lower()]+=1
        if {n.lower(),c.lower()}&omit:continue
        pool[n.split()[0]].append(dict(n=n,alias=c,id=i,family=x['family'],gold=x['color']))
    bins=collections.defaultdict(list)
    tokens=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    cache={}
    def ids(x):
        if x not in cache:cache[x]=[t.encode(x,add_special_tokens=False).ids for t in tokens]
        return cache[x]
    def cost(p):
        a,b=p
        overlap=sum(bool(set(u)&set(v))for x in p for u,v in zip(ids(x['n']),ids(x['alias'])))
        dist=sum(abs(len(u)-len(v))for f in ('n','alias')for u,v in zip(ids(a[f]),ids(b[f])))
        return overlap,dist,key('4728'+a['n']+b['n'])
    for g,items in pool.items():
        opts=[(a,b)for a,b in itertools.combinations([u for u in items if cnt[u['alias'].lower()]==1],2)if a['gold']==b['gold']]
        if not opts:continue
        pair=min(opts,key=cost)
        bins[pair[0]['gold']].append(sorted(pair,key=lambda u:key('side'+u['n'])))
    groups=[]
    for k,pp in bins.items():
        pp.sort(key=lambda p:key('4728'+p[0]['n']))
        for i in range(0,len(pp)-1,2):groups.append(pp[i]+pp[i+1])
    groups.sort(key=lambda p:key('pick'+p[0]['n']))
    print('available',len(groups))
    gs=groups[:128]
    assert len(gs)==128 and len({x['n'].split()[0]for v in gs for x in v})==256
    assert len({x[f].lower()for v in gs for x in v for f in ('n','alias')})==1024
    return gs
def panel28(tag,gs):
    olddoc=read(prev27/f'{tag}.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    rows=[];indices=[]
    for fmt,prefix in enumerate(['Reported','Typical']):
        for i,g in enumerate(gs):
            for a,obj in enumerate(g):
                for f in ['n','alias']:
                    stem='United States.\nPlant name:\n'
                    pre=tok.encode(stem+obj[f]).ids
                    lo=len(tok.encode(stem).ids)
                    for q,ask in enumerate(['flower color','flowering season']):
                        text=stem+obj[f]+'\n'+prefix+' '+ask+':'
                        ids=tok.encode(text).ids
                        assert ids[:len(pre)]==pre and len(ids)-len(pre)==6
                        rows.append(dict(i=i,side=a,form=f,fmt=fmt,q=q,text=text,ids=ids,lo=lo,end=len(pre)))
            for a,b in pairs4:
                for f in [0,1]:
                    for side in [a,b]:
                        for q in [0,1]:indices.append(fmt*2048+i*16+side*4+f*2+q)
    for w,c in zip(vocab,olddoc['cols']):assert tok.encode(' '+w,add_special_tokens=False).ids==c
    assert len(set(tuple(r['ids'])for r in rows))==4096
    return dict(model=describe(tag),cols=olddoc['cols'],rows=rows,indices=indices,train=olddoc['rows'][:2000])
if __name__=='__main__':
    check_write(R,10<<30)
    assert not (R/'seal.json').exists()
    gs=selection()
    print(gs[0],collections.Counter(g[0]['gold']for g in gs))
    write(R/'groups.json',gs)
    for tag in MODELS:
        doc=panel28(tag,gs)
        write(R/f'{tag}.json',doc);print(tag,max(len(r['ids'])for r in doc['rows']))

from p4725_panel import *
prev=R
R=P/'p4726'
def make26():
    old={u['n'].split()[0]for j in (4722,4723,4724,4725)for p in read(P/f'p{j}/pairs.json')for u in p['pair']}
    toks=[Tokenizer.from_file(str(f/'tokenizer.json')) for f in MODELS.values()]
    clue=lambda n:any(w in n.lower()for w in vocab+['gold','violet','grey','lilac','rose','scarlet','cream','autumn','silver','crimson'])
    pool25=collections.defaultdict(list)
    cnt=collections.Counter()
    for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
        n=x['taxon']
        if not valid(n)or clue(n)or x['ok']!='True'or x['altConflict']!='False'or x['partConflict']!='False'or x['color'] not in colors or x['family']in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae'):continue
        c=next((s for s,u,l in json.loads(x['aliases']) if u=='common' and s.isascii() and not clue(s)and 2<len(s)<=38),None)
        if not c:continue
        cnt[c.lower()]+=1
        pool25[n.split()[0]].append(dict(n=n,alias=c,id=i,src='P4535',gold=[[x['color']],[],[],[]]))
    def ids(n):return [t.encode(n,add_special_tokens=False).ids for t in toks]
    bins=collections.defaultdict(list)
    extra=[]
    seen={u["n"]for p in read(prev/"pairs.json")for u in p["pair"]}
    for g,rr in pool25.items():
        good=[u for u in rr if cnt[u['alias'].lower()]==1]
        if g not in old and good:
            extra.append(min(good,key=lambda v:key(v['n'])))
        if g not in old or len(good)<2:continue
        tok={x['n']:(ids(x['n']),ids(x['alias'])) for x in good}
        def cost(u,v):
            a,b=tok[u['n']],tok[v['n']]
            return (sum(bool(set(x)&set(y))for z in [a,b]for x,y in zip(*z)),sum(abs(len(x)-len(y))for p,q in zip(a,b)for x,y in zip(p,q)),key(u['n']+v['n']))
        opt=[(cost(u,v),u,v)for u,v in itertools.combinations(good,2)if u['gold'][0]!=v['gold'][0] and u['n']!=v['n']]
        if not opt:continue
        score,u,v=min(opt,key=lambda e:e[0])
        if u['n']in seen or v['n']in seen:continue
        bins['within'].append((score,dict(group='within',site='US',dual=True,pair=[u,v])))
    print(len(extra),len(bins['within']))
    out=[p for _,p in sorted(bins['within'],key=lambda v:v[0])[:128]]
    extra.sort(key=lambda x:key(x['n']))
    while len(extra)>1 and len(out)<192:
        a=extra.pop()
        b=next((v for v in extra if v['gold'][0]!=a['gold'][0]),None)
        if not b:break
        extra.remove(b)
        out.append(dict(group='new',site='US',dual=True,pair=[a,b]))
    return out
if __name__=='__main__':
    check_write(R,12<<30)
    assert not (R/'seal.json').exists()
    pairs=make26()
    print(collections.Counter(p['group']for p in pairs),pairs[0])
    write(R/'pairs.json',pairs)
    for tag in MODELS:
        doc=panel(tag,pairs)
        print(tag,len(doc['rows']),len(doc['records']),max(len(x['ids'])for x in doc['rows']))
        write(R/f'{tag}.json',doc)

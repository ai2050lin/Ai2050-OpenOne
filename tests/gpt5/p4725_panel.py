from p4724_panel import *
import json
prev=R
R=P/'p4725'
case=P/'p4535/sources/local/cases.csv'
asks=[['Typical flower color','Typical flowering season'],['Usual blossom color','Usual bloom season']]
def make25():
    old={u['n'].split()[0]for j in (4722,4723,4724)for p in read(P/f'p{j}/pairs.json')for u in p['pair']}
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
    for g,rr in pool25.items():
        good=[u for u in rr if cnt[u['alias'].lower()]==1]
        if len(good)<2:continue
        tok={x['n']:(ids(x['n']),ids(x['alias'])) for x in good}
        def cost(u,v):
            a,b=tok[u['n']],tok[v['n']]
            return (sum(bool(set(x)&set(y))for z in [a,b]for x,y in zip(*z)),sum(abs(len(x)-len(y))for p,q in zip(a,b)for x,y in zip(p,q)),key(u['n']+v['n']))
        opt=[(cost(u,v),u,v) for u,v in itertools.combinations(good,2)if u['gold'][0]!=v['gold'][0] and u['n']!=v['n']]
        if opt:
            score,u,v=min(opt,key=lambda e:e[0])
            bins[g in old].append((score,dict(group='repeat'if g in old else 'fresh',site='US',dual=True,pair=[u,v])))
    print('available', {k:len(v) for k,v in bins.items()})
    out=[p for _,p in sorted(bins[False],key=lambda x:x[0])[:120]]
    out+=[p for _,p in sorted(bins[True],key=lambda x:x[0])[:max(0,120-len(out))]]
    out+=[dict(group='bridge',site=p['site'],dual=False,pair=p['pair'])for p in read(prev/'pairs.json')if p['split']=='test']
    return out
def panel(tag,pairs):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    records=[];rows=[];controls=[]
    for i,p in enumerate(pairs):
        for form in (['n','alias'] if p['dual']else ['n']):
            records.append(dict(i=i,form=form,group=p['group']))
            for side,u in enumerate(p['pair']):
                stem=('United States.'if p['site']=='US'else 'New South Wales, Australia.')+'\nPlant name:\n'
                pre=tok.encode(stem+u[form]).ids
                lo=len(tok.encode(stem).ids)
                assert pre[:lo]==tok.encode(stem).ids
                for fmt,qs in enumerate(asks):
                    for q,phrase in enumerate(qs):
                        def row(name,typ):
                            text=stem+name+'\n'+phrase+':'
                            return dict(i=i,form=typ,side=side,fmt=fmt,q=q,text=text,ids=tok.encode(text).ids)
                        r=row(u[form],form)
                        assert r['ids'][:len(pre)]==pre and len(r['ids'])-len(pre)==6
                        rows.append(dict(**r,lo=lo,end=len(pre)))
                        if form=='n' and q==0:
                            controls.extend([row(u['n'].split()[0],'genus'),row('Unknown','blank')])
    return dict(records=records,rows=rows+controls,model=describe(tag),cols=read(prev/f'{tag}.json')['cols'])
if __name__=='__main__':
    check_write(R,12<<30)
    assert not (R/'seal.json').exists()
    pairs=make25()
    print(collections.Counter(p['group'] for p in pairs),pairs[0])
    write(R/'pairs.json',pairs)
    for tag in MODELS:
        doc=panel(tag,pairs)
        print(tag,len(doc['rows']),len(doc['records']),max(len(x['ids'])for x in doc['rows']))
        write(R/f'{tag}.json',doc)

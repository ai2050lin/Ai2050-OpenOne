from p4729_model import *
def selection():
    pool=collections.defaultdict(list);cnt=collections.Counter()
    clue=lambda n:any(w in n.lower()for w in vocab+['gold','violet','grey','lilac','rose','scarlet','cream','autumn','silver','crimson'])
    for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
        n=x['taxon']
        if not valid(n)or clue(n)or x['ok']!='True'or x['altConflict']!='False'or x['partConflict']!='False'or x['color']not in colors or x['family']in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae'):continue
        c=next((s for s,u,l in json.loads(x['aliases']) if u=='common' and s.isascii() and not clue(s)and 2<len(s)<=38),None)
        if not c:continue
        cnt[c.lower()]+=1
        pool[n.split()[0]].append(dict(n=n,alias=c,id=i,family=x['family'],gold=x['color']))
# eligible with a unique alternate name
    tok=[Tokenizer.from_file(str(m/'tokenizer.json'))for m in MODELS.values()]
    cache={}
    def ids(v):
        if v not in cache:cache[v]=[t.encode(v,add_special_tokens=False).ids for t in tok]
        return cache[v]
    def cost(p):
        a,b=p
        dif=[abs(len(x)-len(y))for field in ['alias','n']for x,y in zip(ids(a[field]),ids(b[field]))]
        overlap=sum(bool(set(u)&set(v))for x in p for u,v in zip(ids(x['n']),ids(x['alias'])))
        return overlap,sum(x>0 for x in dif),sum(dif),key('4730'+a['n']+b['n'])
    training={v['n'].split()[0] for g in read(prev29/'groups.json') for v in g}
    seen=training|{v['n'].split()[0] for g in read(prev27/'pairs.json')for v in g['pair']}|{v['n'].split()[0] for v in read(prev27/'extra.json')}
    pairs=[];screen={}
    for genus,allitems in pool.items():
        items=[v for v in allitems if cnt[v['alias'].lower()]==1]
        if len(set(x['gold']for x in items))>=2:screen.update({x['id']:x for x in items})
        for diff in (False,True):
            if not diff and genus in training:continue
            opts=[(a,b)for a,b in itertools.combinations(items,2)if (a['gold']!=b['gold'])==diff]
            if opts:
                gt=sorted(min(opts,key=cost),key=lambda x:key('flip'+x['n']))
                pairs.append(dict(genus=genus,diff=diff,hold=genus not in training,fresh=genus not in seen,pair=gt))
    pairs.sort(key=lambda p:(not p['fresh'],p['diff'],key(p['genus'])))
    return pairs,list(screen.values())
prev29=R
R=P/'p4730'
def make(tag,pairs,screen):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    old=read(prev29/f'{tag}.json')
    rows=[];table={}
    def row(x,form,ask):
        stem='United States.\nPlant name:\n'
        text=stem+x[form]+'\n'+ask+':'
        if text not in table:
            ids=tok.encode(text).ids;pre=tok.encode(stem+x[form]).ids
            assert ids[:len(pre)]==pre
            table[text]=len(rows)
            rows.append(dict(text=text,lo=len(tok.encode(stem).ids),end=len(pre),ids=ids))
        return table[text]
    asks=['Reported flower color','Usual flower color']
    idx=np.array([row(v,f,a)for p in pairs for f in ['n','alias'] for a in asks for v in p['pair']])
    n=len(rows)
    natural=[row(v,f,a)for v in screen for f in ['n','alias']for a in asks]
    nr=len(rows)
    train=[row(v,f,asks[0])for g in read(prev29/'groups.json')for v in g for f in ['n','alias']]
    assert [rows[i]['ids']for i in train]==[r['ids']for r in old['rows'][::2]]
    eq=[i for i,r in enumerate(idx)if rows[r]['end']==rows[idx[i^1]]['end']]
    assert all(len(rows[idx[i]]['ids'])==len(rows[idx[i^1]]['ids']) for i in eq)
    print(tag,n,nr,len(rows),max(len(u['ids'])for u in rows),len(eq),len(idx))
    return dict(model=describe(tag),cols=old['cols'],rows=rows,idx=idx.tolist(),eq=eq,train=train,screen=natural,real=nr,n=n)
if __name__=='__main__':
    check_write(R,10<<30)
    assert not (R/'seal.json').exists()
    assert read(R/'verified.json')=={**read(prev29/'verified.json'),**read(prev29/'final.json')}
    pairs,screen=selection()
    print(len(pairs),len(screen),pairs[0],collections.Counter((p['fresh'],p['diff'])for p in pairs))
    write(R/'pairs.json',pairs);write(R/'screen.json',screen)
    for tag in MODELS:write(R/f'{tag}.json',make(tag,pairs,screen))
    if 'seal' in sys.argv:
        src=R.parent.parent
        files=[case,*R.glob('*.json'),*R.glob('*.npz'),R/'protocol.md',*src.glob('p4730*.py')]
        files.extend(ROOT/f for f in read(prev29/'seal.json') if f.endswith('.py'))
        for tag in MODELS:files.extend([prev29/f'{tag}_W.npz',prev29/tag/'trace.npy',prev29/tag/'arms.json'])
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
        print('sealed',time.strftime('%F %T'))

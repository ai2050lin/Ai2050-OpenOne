from p4751_sources import *
def build():
    assert sha(case)==read(p30/'seal.json')[str(case.relative_to(ROOT))]
    a=read(past/'items.json');old=a['train']+a['test']+read(old50/'pairs.json')
    used={n.casefold()for x in old for n in x['names']}
    genera={x['g']for x in a['train']+a['test']}
    aliases=collections.defaultdict(set);cand=[]
    clue=lambda s:any(x in s.lower()for x in vocab+['gold','violet','grey','lilac','rose','scarlet','cream','silver','crimson'])
    for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
        n=x['taxon'];c=[s for s,u,l in json.loads(x['aliases']or'[]')if u=='common']
        for s in c:aliases[s.casefold()].add(n)
        if not valid(n)or n.split()[0]in genera or clue(n)or x['ok']!='True'or x['partConflict']!='False'or x['altConflict']!='False'or x['color']not in vocab[:11]or {v.casefold()for v in [n]+c}&used:continue
        b=next((v for v in c if 2<len(v)<=38 and v.isascii()and not clue(v)),None)
        if b:cand.append(dict(id=i,names=[n,b],family=x['family'],color=x['color']))
    toks=[Tokenizer.from_file(str(path/'tokenizer.json')) for path in MODELS.values()]
    pool=[]
    for v in cand:
        if len(aliases[v['names'][1].casefold()])!=1:continue
        lens=[len(t.encode(' '+n,add_special_tokens=False).ids)for t in toks for n in v['names']]
        if min(lens)>=3 and max(lens)<=12:pool.append(dict(v,lens=lens))
    print(len(pool),Counter(x['color']for x in pool))
    rng=np.random.default_rng(4751);rng.shuffle(pool)
    pairs=[]
    for col in vocab[:11]:
        p=[x for x in pool if x['color']==col]
        while len(p)>1:
            x=p.pop()
            def cost(y):
                diff=[abs(i-j)for i,j in zip(x['lens'],y['lens'])]
                return sum(h!=0 for h in diff),sum(diff),x['family']!=y['family']
            y=min(p,key=cost);p.remove(y);pairs.append([x,y])
    rng.shuffle(pairs)
    pairs=pairs[:256];write(R/'pairs.json',pairs)
    print('pairs',len(pairs),len(set(n.lower()for p in pairs for v in p for n in v['names'])))
    for k,tk in zip(MODELS,toks):
        doc=read(old50/(k+'.json'))
        del doc['color'],doc['season']
        test=[]
        for i,x in enumerate(sum(pairs,[])):
            for form,name in enumerate(x['names']):
                pre='Plant profile: ';text=pre+name+'\nTypical blossom color:'
                tok=tk.encode(text);pos=[j for j,(a,b)in enumerate(tok.offsets)if b>len(pre)and a<len(pre)+len(name)]
                assert 3<=len(pos)<=12
                test.append(dict(text=text,name=name,ids=tok.ids,N=pos,R=list(range(pos[-1]+1,len(tok.ids)-1)),form=form,i=i,gold=vocab.index(x['color'])))
        doc['test']=test
        for part in ('train','test'):
            rows=doc[part]
            assert all(r['gold']==rows[i^2]['gold']and len(r['N'])<=12 for i,r in enumerate(rows))
            print(k,part,len(rows),max(len(v['ids'])for v in rows),sum(len(v['N'])==len(rows[i^2]['N'])for i,v in enumerate(rows)))
        write(R/(k+'.json'),doc)
if __name__=='__main__':
    if 'seal' in sys.argv:
        files=[*src.glob('p4751*.py'),*R.glob('*.json'),R/'protocol.md',past/'items.json',case,old50/'pairs.json',old50/'final.json',*[old50/(k+'.json')for k in MODELS]]
        assert len(read(R/'verified.json'))==573 and not(R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:build()

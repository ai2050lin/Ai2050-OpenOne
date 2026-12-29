"""Natural 4-query paired panel, no reuse of the previous genera for primary inference."""
from p4722_panel import *
import json,functools
prev=R
R=P/'p4723'
case=P/'p4535/sources/local/cases.csv'
prompts=['Usual flower color','Usual leaf color','Usual leaf arrangement','Usual flowering season']
def key(n):return hashlib.sha256(('P4723|'+str(n)).encode()).hexdigest()
def prepare():
    old=read(prev/'pairs.json');ban={p['g']for p in old}
    tokens=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    @functools.lru_cache(None)
    def length(n):return [len(t.encode(n,add_special_tokens=False).ids) for t in tokens]
    def equal(a,b):return length(a['n'])==length(b['n'])
    def clue(n):return any(w in n.lower() for w in vocab+['gold','violet','grey','lilac','rose','scarlet','cream','autumn','silver','crimson'])
    def keep(n):return valid(n) and n.split()[0]not in ban and not clue(n)
    pool=collections.defaultdict(list)
    counts=collections.Counter()
    for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
        n=x['taxon']
        if not keep(n)or x['ok']!='True'or x['altConflict']!='False'or x['partConflict']!='False'or x['color'] not in colors or x['family']in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae'):continue
        alias=next((c for c,u,l in json.loads(x['aliases'])if u=='common' and c.isascii()and not clue(c)and max(length(c))<=10),None)
        if alias:counts[alias.lower()]+=1
        pool['US',x['genus']].append(dict(n=n,alias=alias,id=i,src='P4535',gold=[[x['color']],[],[],[]]))
    vals=collections.defaultdict(lambda:collections.defaultdict(set))
    for f in [AU,*orders]:
        for r in csv.DictReader(f.open(encoding='utf-8-sig')):
            if f!=AU and r['trait_name']!='leaf_phyllotaxis':continue
            vals[r['taxon_name']][r['trait_name']].add(r.get('value',r.get('trait_value')))
    for n,a in vals.items():
        if not keep(n):continue
        f,l,s=[next(iter(a[k]))if len(a[k])==1 else '' for k in ['flower_colour','leaf_phyllotaxis','flowering_time']]
        season={((i+1)//3+1)%4 for i,v in enumerate(s)if v=='y'} if re.fullmatch('[yn]{12}',s) else set()
        fl={'yellow_orange':['yellow','orange'],'red_brown':['red','brown'],'blue_purple':['blue','purple'],'white_cream':['white']}.get(f,[])
        gold=[fl,[],[l] if l in vocab[11:13]else [],[vocab[13+next(iter(season))]]if len(season)==1 else []]
        if any(gold):pool['AU',n.split()[0]].append(dict(n=n,alias=None,id=n,src='AU',gold=gold,raw=[f,l,s]))
    options=collections.defaultdict(list)
    for (region,g),objects in pool.items():
        if len(objects)<2:continue
        for x in objects:
            if x['alias']and counts[x['alias'].lower()]>1:x['alias']=None
        for a,b in itertools.combinations(sorted(objects,key=lambda x:key(x['n']))[:96],2):
            if a['n']==b['n']or not equal(a,b):continue
            pat=''.join('?' if not u or not v else '=' if u==v else '!' for u,v in zip(a['gold'],b['gold']))
            dual=bool(a['alias'] and b['alias'])
            priority=10*pat.count('!')+2*pat.count('=')+6*dual+10*(pat[2]=='!')+6*(pat[0]=='='and '!' in pat)
            options[g].append(dict(region=region,g=g,pair=[a,b],dual=dual,priority=priority,pattern=pat,role='test'))
    best=[max(opts,key=lambda x:x['priority'])for opts in options.values()]
    pairs=[]
    for reg,budget in [('US',56),('AU',80)]:
        a=sorted([x for x in best if x['region']==reg],key=lambda x:(-x['priority'],key(x['g'])))
        print(reg,len(a),collections.Counter(p['pattern']for p in a[:budget]))
        pairs+=a[:budget]
    seen={x['n']for p in pairs+old for x in p['pair']}
    # Calibration only: do not pool these non-congeneric pairs into the independent test.
    source=[]
    for i,x in enumerate(csv.DictReader(US.open(encoding='utf8')),2):
        n=' '.join(x['scientific_name'].split()[:2]);c=x['common_name'].strip().lower()
        f,l,s=x['Flower Color'].lower(),x['Foliage Color'].lower(),x['Bloom Period'].lower().split()
        if x['rank']!='Species'or not valid(n)or f not in colors or l not in ['green','dark green','red']or not s or s[-1]not in vocab[13:]:continue
        if n in seen and l!='red':continue
        source.append(dict(n=n,alias=c if c and not clue(c) and c.isascii() else None,id=i,src='US',gold=[[f],[l.replace('dark ','')],[],[s[-1]]],raw=[f,l,' '.join(s)]))
    used=set();m=0
    for a in sorted(source,key=lambda v:(v['gold'][1]!=['red'],key(v['n']))):
        if a['n']in used or m>=32:continue
        cand=[x for x in source if x['n'] not in used and x['n']!=a['n'] and x['gold'][3]!=a['gold'][3] and x['gold'][1]==['green']]
        if not cand:continue
        b=max(cand,key=lambda x:(a['gold'][0]==x['gold'][0],bool(a['alias'] and x['alias']),equal(a,x),key(x['n'])))
        pairs.append(dict(region='US',g='supp'+str(m),pair=[a,b],dual=bool(a['alias'] and b['alias']),role='supp'))
        used.update([a['n'],b['n']]);m+=1
    # Add disjoint diagnostic pairs when within-genus opposite leaf arrangements are scarce.
    busy={p['g']for p in pairs}|ban
    opts=[z for (site,g),zz in pool.items()if site=='AU' and g not in busy for z in zz if z['gold'][2]]
    for j in range(24):
        pick=[]
        for y in ['alternate','opposite']:
            c=[x for x in opts if x['gold'][2]==[y] and x['n'].split()[0]not in busy]
            z=max(c,key=lambda u:(bool(u['gold'][0]),bool(u['gold'][3]),int(bool(pick) and equal(pick[0],u)),key(u['n'])))
            busy.add(z['n'].split()[0]);pick.append(z)
        pairs.append(dict(region='AU',g='supp'+str(m),pair=pick[::1-2*(j%2)],dual=False,role='supp'));m+=1
    print('all',len(pairs),'supp',m,'dual',sum(p['dual']for p in pairs),'red',sum(x['gold'][1]==['red']for p in pairs for x in p['pair']))
    return pairs
def material(tag,pairs):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    rows=[]
    for i,p in enumerate(pairs):
        stem=('Australia, New South Wales.\n'if p['region']=='AU'else 'United States.\n')+'Species:\n'
        for form in ['name','alias','genus','none']:
            if form=='alias' and not p['dual']or form=='genus' and p['role']!='test':continue
            if form=='none'and any(r['form']=='none'and r['text'].startswith(stem)for r in rows):continue
            names=([p['g']] if form=='genus' else ['Unknown'] if form=='none' else [v['n' if form=='name'else 'alias']for v in p['pair']])
            sizes=[]
            for j,n in enumerate(names):
                pre=tok.encode(stem+n).ids;start=len(tok.encode(stem).ids)
                assert tok.encode(stem).ids==pre[:start]
                for f,end in enumerate([':',' is']):
                    for a,word in enumerate(prompts):
                        text=stem+n+'\n'+word+end;ids=tok.encode(text).ids
                        assert ids[:len(pre)]==pre and ids[-1:]==tok.encode(end,add_special_tokens=False).ids
                        sizes.append(len(ids))
                        rows.append(dict(text=text,ids=ids,lo=start,end=len(pre),i=i,j=j,a=a,f=f,form=form))
            if form=='name' and p['role']=='test':assert len(set(sizes))==1
    rows.sort(key=lambda r:r['form']!='name')
    print(tag,len(rows),max(len(x['ids'])for x in rows))
    cols=[[tok.encode(' '+w,add_special_tokens=False).ids[0]]for w in vocab]
    assert cols==read(prev/f'{tag}.json')['cols']
    return dict(model=describe(tag),rows=rows,cols=cols)
if __name__=='__main__':
    check_write(R,10<<30);assert not (R/'seal.json').exists()
    pairs=prepare()
    write(R/'pairs.json',pairs)
    print(pairs[0],next(p for p in pairs if p['role']=='supp'))
    for tag in MODELS:write(R/f'{tag}.json',material(tag,pairs))

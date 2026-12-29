"""P4722. One non-repeating pair per genus, natural names, two suffix families."""
from p4609_panel import ROOT,P,check_write,sha,read,write,Tokenizer
from research_models import MODELS,describe
import csv,re,collections,itertools,hashlib,sys,time
R=P/'p4722'
US=P/'p4464/source/plants.csv'
AU=P/'plant_part_color_material_v1/upstream/data/NHNSW_2014_2/data.csv'
extra=P/'p4720/roster.json'
orders=[AU.parent.parent/f/'data.csv' for f in ['NHNSW_2023','NHNSW_2024','RBGV_2023']]
colors='black blue brown gray green orange pink purple red white yellow'.split()
vocab=colors+'alternate opposite spring summer fall winter'.split()
ranges=[(0,11),(0,11),(11,13),(13,17)]
frames=[['Flower color','Leaf color','Leaf arrangement','Flowering season'],['Typical color of its flowers','Typical color of its leaves','Arrangement of leaves on the stem','Usual season of bloom']]
def key(x):return hashlib.sha256(('4722/'+str(x)).encode()).hexdigest()
def valid(n):
    return re.fullmatch('[A-Z][a-z]+ [a-z-]+',n) and int(hashlib.sha256(('4582/'+n.split()[0]).encode()).hexdigest()[:8],16)%5 and not re.search('altern|oppos|oppon|albi|lute[au]|rubr|flav[au]|purpur|vernali|aestival|autumn|hiemal',n.lower())
def roster():
    db={}
    records=list(csv.DictReader(US.open(encoding='utf8')))
    freq=collections.Counter(' '.join(r['scientific_name'].split()[:2])for r in records if r['rank']=='Species')
    alt=collections.Counter(r['common_name'].strip().lower()for r in records)
    for i,r in enumerate(records,2):
        n=' '.join(r['scientific_name'].split()[:2]);c=r['common_name'].strip().lower()
        if r['rank']!='Species' or r['group']not in ['Dicot','Monocot'] or freq[n]!=1 or not valid(n):continue
        f,l,s=[r[k].lower()for k in ('Flower Color','Foliage Color','Bloom Period')]
        if f not in colors:continue
        if not c or alt[c]>1 or not c.isascii() or any(y in c for y in vocab+['violet','grey','autumn']):c=None
        season=s.split()[-1] if s else None
        db[n]=dict(n=n,alias=c,site='US',src='US',id=i,gold=[[f],[l.replace('dark ','')] if l.replace('dark ','')in colors else [],[],[season] if season in vocab[13:] else []],raw=[f,l,s])
    for i,x in enumerate(read(extra)['plants']):
        n,c=x['names']
        if valid(n) and n not in db and x['type']=='common' and not any(y in c.lower()for y in vocab+['autumn']):
            db[n]=dict(n=n,alias=c,site='US',src='P4720',id=i,gold=[[colors[x['gold'][0]]],[],[],[]])
    vals=collections.defaultdict(lambda:collections.defaultdict(set))
    for r in csv.DictReader(AU.open(encoding='utf-8-sig')):
        vals[r['taxon_name']][r['trait_name']].add(r['value'])
    for f in orders:
        for r in csv.DictReader(f.open(encoding='utf-8-sig')):
            if r['trait_name']=='leaf_phyllotaxis':
                vals[r['taxon_name']]['leaf_phyllotaxis'].add(r.get('value',r.get('trait_value')))
    for n,a in vals.items():
        if not valid(n) or n in db:continue
        f,l,s=[next(iter(a[k])) if len(a[k])==1 else '' for k in ['flower_colour','leaf_phyllotaxis','flowering_time']]
        season={((j+1)//3+1)%4 for j,v in enumerate(s) if v=='y'} if re.fullmatch('[yn]{12}',s) else set()
        fl={'yellow_orange':['yellow','orange'],'red_brown':['red','brown'],'blue_purple':['blue','purple'],'white_cream':['white']}.get(f,[])
        if l not in vocab[11:13] and len(season)!=1:continue
        gold=[fl,[],[l] if l in vocab[11:13] else [],[vocab[13+next(iter(season))]] if len(season)==1 else []]
        db[n]=dict(n=n,alias=None,site='AU',src='NSW',id=n,gold=gold,raw=[f,l,s])
    bins=collections.defaultdict(list)
    for n,x in db.items():bins[x['site'],n.split()[0]].append(x)
    choices=collections.defaultdict(list)
    for (site,g),rows in bins.items():
        if site=='AU' and any(x['site']=='US' for x in bins.get(('US',g),[]) ) and len(bins['US',g])>1:continue
        def priority(pair):
            x,y=pair
            flags=['?' if not a or not b else '=' if a==b else '!' for a,b in zip(x['gold'],y['gold'])]
            alias=all(z['alias'] for z in pair)
            return (8*flags.count('!')+flags.count('=')+10*(site=='US' and alias)+14*('!' in flags[2:] and flags[0]=='=')+10*(flags[2]=='!')+8*(flags[1]=='!'),key(x['n']))
        if len(rows)<2:continue
        cand=sorted(rows,key=lambda a:key(a['n']))[:100]
        pair=list(max(itertools.combinations(cand,2),key=priority))
        dual=all(v['alias']for v in pair)
        kind=('A' if site=='AU' else 'U' if all(v['src']=='US'for v in pair) else 'X')
        choices[kind].append(dict(g=g,pair=pair,dual=dual,kind=kind,priority=priority(pair)[0]))
    pairs=[]
    for kind,limit in [('U',65),('X',54),('A',96)]:
        group=choices[kind]
        print(kind,len(group))
        selected=sorted(group,key=lambda a:(a['g']!='Helianthus',-a['priority'],key(a['g'])))[:limit]
        for j,p in enumerate(sorted(selected,key=lambda a:key(a['g']))):
            p['dev']=j%3==0 and p['g']!='Helianthus'
            pairs.append(p)
    assert len(set(p['g']for p in pairs))==len(pairs)
    return pairs
def doc(tag,pairs):
    t=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    cols=[t.encode(' '+w,add_special_tokens=False).ids for w in vocab]
    assert all(len(z)==1 for z in cols)
    rows=[]
    for i,p in enumerate(pairs):
        stem=('New South Wales, Australia.\n' if p['kind']=='A' else 'United States.\n')+'Plant:\n'
        for form in ['latin','alias','genus','blank']:
            if form=='alias' and not p['dual']:continue
            names={'latin':[x['n'] for x in p['pair']],'alias':[x['alias']for x in p['pair']],'genus':[p['g']],'blank':['Unknown']}[form]
            if form=='blank' and any(x['form']=='blank' and x['text'].startswith(stem) for x in rows):continue
            for j,n in enumerate(names):
                pre=stem+n;lo=len(t.encode(stem).ids);ids=t.encode(pre).ids
                for h,frame in enumerate(frames):
                    for k,q in enumerate(frame):
                        text=pre+'\n'+q+':';v=t.encode(text).ids
                        assert v[:len(ids)]==ids and ids[:lo]==t.encode(stem).ids and t.decode(v[-1:])==':'
                        rows.append(dict(pair=i,side=j,form=form,h=h,k=k,lo=lo,end=len(ids),text=text,ids=v))
    print(tag,len(rows),max(len(r['ids'])for r in rows))
    return dict(model=describe(tag),cols=cols,rows=rows)
if __name__=='__main__':
    check_write(R,16<<30)
    assert not (R/'seal.json').exists()
    assert sha(US)=='aa30143ed0ed5e35f765961ecc84b0a12ecabfa3ebc5e26cd7d89502252eef1a'
    assert sha(AU)==read(P/'p4619/lock.json')[str(AU.relative_to(ROOT))]
    pairs=roster()
    print('pairs dev dual',len(pairs),sum(p['dev']for p in pairs),sum(p['dual']for p in pairs))
    print(collections.Counter(''.join('?' if not a or not b else '=' if a==b else '!' for a,b in zip(*[z['gold'] for z in p['pair']]))for p in pairs))
    print(next(p for p in pairs if p['g']=='Senecio'))
    write(R/'pairs.json',pairs)
    for tag in MODELS:write(R/(tag+'.json'),doc(tag,pairs))

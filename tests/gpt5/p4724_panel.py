"""P4724. Reuse P4722 cleaned roster and season encoding, with new genus-disjoint matches."""
from p4722_panel import *
R=P/"p4724"
def pool():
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
    return db
def make():
    old={u['n'].split()[0]for j in (4722,4723)for p in read(P/f'p{j}/pairs.json')for u in p['pair']}
    data=pool()
    K=lambda x:hashlib.sha256(('4724'+str(x)).encode()).hexdigest()
    toks=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    def hints(c):
        return any(re.search(r'\b'+w+r'\b',c.lower())for w in vocab+['violet','grey','autumn','gold','scarlet','crimson','rose','cream'])
    for v in data.values():
        if v['alias']and hints(v['alias']):v['alias']=None
    result=[]
    for split in ['dev','test']:
        for site in ['US','AU']:
            rows=[v for v in data.values()if v['site']==site and v['gold'][0]and v['gold'][3] and not hints(v['n'])and ((v['n'].split()[0]in old)==(split=='dev'))]
            lens={v['n']:[len(t.encode(v['n'],add_special_tokens=False).ids)for t in toks]for v in rows}
            options=[[],[]]
            for a,b in itertools.combinations(sorted(rows,key=lambda v:K(v['n'])),2):
                flags=[a['gold'][i]==b['gold'][i]for i in (0,3)]
                if sum(flags)!=1:continue
                same=a['n'].split()[0]==b['n'].split()[0]
                if same and split=='test':continue
                dual=bool(a['alias']and b['alias'])
                gap=sum(abs(x-y)for x,y in zip(lens[a['n']],lens[b['n']]))
                options[int(flags[0])].append(((-int(same),-int(dual),gap,K([a['n'],b['n']])),a,b))
            for opt in options:opt.sort(key=lambda v:v[0],reverse=True)
            used=set()
            def keyid(x):return x['n'].split()[0]
            k=0
            while any(options)and k<(70 if split=='dev' else 100):
                pick=options[k%2]or options[1-k%2]
                _,a,b=pick.pop()
                if keyid(a)in used or keyid(b)in used:continue
                used.update([keyid(a),keyid(b)])
                if K(a['n']+b['n'])[1]in '12345678':a,b=b,a
                result.append(dict(split=split,kind='season'if a['gold'][0]==b['gold'][0]else 'flower',site=site,dual=bool(a['alias']and b['alias']),pair=[a,b]))
                k+=1
    return result
def doc24(tag,pairs):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    rows=[];records=[]
    for split in ['dev','test']:
        for i,p in enumerate(pairs):
            if p['split']!=split:continue
            for form in ['n','alias']:
                if form=='alias'and not p['dual']:continue
                records.append(dict(i=i,form=form,split=split))
                for j,v in enumerate(p['pair']):
                    n=v[form]
                    stem=('United States.'if p['site']=='US'else 'New South Wales, Australia.')+'\nPlant name:\n'
                    pre=tok.encode(stem+n).ids
                    lo=len(tok.encode(stem).ids)
                    assert tok.encode(stem).ids==pre[:lo]
                    for f,end in enumerate([':',' is']):
                        for q,attr in enumerate(['flower color','flowering season']):
                            ask=('Usual '+attr if split=='dev'else 'The typical '+attr+' of this plant')
                            txt=stem+n+'\n'+ask+end
                            ids=tok.encode(txt).ids
                            assert ids[:len(pre)]==pre and ids[-1:]==tok.encode(end,add_special_tokens=False).ids
                            rows.append(dict(i=i,form=form,side=j,fmt=f,q=q,text=txt,ids=ids,lo=lo,end=len(pre)))
    N=len(rows)
    for r in rows[:N]:
        if r['form']!='n':continue
        for typ,n in [('genus',pairs[r['i']]['pair'][r['side']]['n'].split()[0]),('blank','Unknown')]:
            a=r['text'].split('\n');a[2]=n
            text='\n'.join(a)
            rows.append(dict(i=r['i'],form=typ,side=r['side'],fmt=r['fmt'],q=r['q'],text=text,ids=tok.encode(text).ids))
    return dict(model=describe(tag),records=records,cols=read(P/'p4723'/f'{tag}.json')['cols'],rows=rows)
if __name__=='__main__':
    check_write(R,10<<30)
    assert not (R/'seal.json').exists()
    pairs=make()
    print(collections.Counter((p['split'],p['site'],p['kind'],p['dual'])for p in pairs))
    print(collections.Counter((p['split'],p['kind'])for p in pairs),next(x for x in pairs if x['split']=='test'))
    write(R/'pairs.json',pairs)
    for t in MODELS:
        data=doc24(t,pairs)
        print(t,len(data['rows']),len(data['records']),max(len(x['ids']) for x in data['rows']))
        write(R/f'{t}.json',data)

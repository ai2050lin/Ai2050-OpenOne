"""Matched colour donors, held-out new nouns, botanical alias panel."""
from p4691_panel import *
bank=B
B=P/'p4692'
templates=['Picture the {}.\nWhich color is most typical? Answer:',
           'Regarding the {}.\nIts most common color is']
botanical='Consider the {}.\nWhat color are its flowers? Answer:'
def encode(tok,template,name):
    text=template.format(name)
    prefix=template.split('{}')[0]
    before=tok.encode(prefix.rstrip()).ids
    through=tok.encode(prefix+name).ids
    ids=tok.encode(text).ids
    assert through[:len(before)]==before and ids[:len(through)]==through
    return dict(word=name,text=text,lo=len(before),hi=len(through),ids=ids)
def aliases(tokenizers):
    assert sha(source)=='aa30143ed0ed5e35f765961ecc84b0a12ecabfa3ebc5e26cd7d89502252eef1a'
    with source.open(encoding='utf-8-sig') as stream:
        data=[r for r in csv.DictReader(stream) if r['rank']=='Species']
    counts=collections.Counter(r['common_name'].lower().strip() for r in data)
    prior={v['obj'] for v in plants()}
    items=[]
    for row in data:
        latin=' '.join(row['scientific_name'].split()[:2])
        common=row['common_name'].lower().strip()
        color=row['Flower Color'].lower()
        if not re.fullmatch('[A-Z][a-z]+ [a-z-]+',latin) or not common or counts[common]!=1:continue
        if not common.isascii() or color not in colors or not row['family']:continue
        if any(w in (latin.lower()+' '+common) for w in colors+['grey']):continue
        if latin.lower()==common:continue
        names=[latin,common]
        pieces=[[tok.encode(' '+w,add_special_tokens=False).ids for w in names] for tok in tokenizers]
        if any(set(a)&set(b) for a,b in pieces):continue
        items.append(dict(names=names,group=latin.split()[0],family=row['family'],gold=colors.index(color),
                          obj=row['symbol'],prior=row['symbol'] in prior,lengths=[[len(v) for v in pair]for pair in pieces]))
    return items
def rotate(rows):
    # Rows for held-out objects come in two adjacent frames.
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['group'],r['hi']-r['lo'],r['frame']].append(i)
    for group in groups.values():
        for i,j in zip(group,group[1:]+group[:1]):rows[i]['cycle']=j
def known(tag):
    rows=sum([read(bank/f'{tag}_{part}.json')[::2]for part in ['dev','test']],[])
    y=np.concatenate([np.load(bank/d/'arms.npz')['base'][::2] for d in [tag[0]+'t',tag[0]]])
    rotate(rows)
    rng=np.random.default_rng(4692)
    for i,r in enumerate(rows):
        r['winner']=int(y[i].argmax())
        r['id']=i
        for key,samegroup,samecolor in [('like',1,1),('different',1,0),('outside',0,1)]:
            valid=[j for j,q in enumerate(rows) if i!=j and (r['group']==q['group'])==samegroup
                   and (y[i].argmax()==y[j].argmax())==samecolor and r['hi']-r['lo']==q['hi']-q['lo']]
            r[key]=int(rng.choice(valid))if valid else -1
        r['complete']=min(r[k] for k in ['like','different','outside'])>=0
    print(tag,'full',sum(r['complete']for r in rows[72:]),'cherry',[(k,rows[rows[84][k]]['word'])for k in ['like','different','outside']])
    return rows
def build():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    toks=[Tokenizer.from_file(str(path/'tokenizer.json'))for path in (Q,G)]
    oldnames=set(np.array(read(bank/'packs.json')).ravel())
    candidates=catalog()
    fresh=[w for w in candidates if w not in oldnames]
    rng=np.random.default_rng(4692)
    rng.shuffle(fresh)
    plants_all=aliases(toks)
    print('flora',len(plants_all),sum(p['prior']for p in plants_all))
    groups=collections.defaultdict(list)
    for i,p in enumerate(plants_all):groups[p['group'],p['gold']].append(i)
    paired=[p for p in plants_all if len(groups[p['group'],p['gold']])>1]
    print('paired',len(paired),sum(p['prior']for p in paired))
    write(B/'aliases.json',plants_all)
    for m,(tag,tok) in enumerate(zip(models,toks)):
        rows=known(tag)
        write(B/f'{tag}_known.json',rows)
        unseen=[]
        for i,w in enumerate(fresh):
            for f,template in enumerate(templates):
                r=encode(tok,template,w)
                assert r['ids'][r['lo']:r['hi']]==candidates[w][m+1]
                unseen.append(dict(r,frame=f,group=candidates[w][0],obj=i))
        rotate(unseen)
        print('new',len(fresh),sum(i!=r['cycle'] for i,r in enumerate(unseen)))
        write(B/f'{tag}_new.json',unseen)
        names=[]
        for i,p in enumerate(paired):
            for a,w in enumerate(p['names']):
                r=encode(tok,botanical,w)
                ids=r['ids'][r['lo']:r['hi']]
                assert ids==tok.encode(' '+w,add_special_tokens=False).ids
                names.append(dict(r,obj=p['obj'],gold=p['gold'],group=p['group'],family=p['family'],prior=p['prior'],alias=a))
        for i,r in enumerate(names):
            target=names[i^1]
            ids=set(r['ids'][r['lo']:r['hi']])
            valid=[j for j,q in enumerate(names) if q['obj']!=r['obj'] and q['alias']!=r['alias']
                   and q['group']==r['group'] and q['gold']==r['gold'] and not ids.intersection(q['ids'][q['lo']:q['hi']])]
            r['wrong']=min(valid,key=lambda j:abs(names[j]['hi']-target['hi']),default=-1)
            r['matched']=r['wrong']>=0 and names[r['wrong']]['hi']==target['hi']
        print('alias',len(names),sum(r['matched']for r in names),sum(r['wrong']>=0 for r in names))
        write(B/f'{tag}_names.json',names)
if __name__=='__main__':build()

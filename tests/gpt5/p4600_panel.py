"""New families relative to P4595–99. Select references without checking their labels."""
from p4599_factor import *
D99=D
D=P/'p4600'
parent='4443b48bde88b9fabc4b9614653fbd25e01901275b4fc6b96e1c1a25af787463'
frames=[('Field guide.\nSpecies\n','\nUsual blossom tint: "'),('Plant survey.\nSpecies\n','\nMost common flower color: "')]
def guard():
    check_write(D,8*2**30)
    check(D99/'final.json',parent)
    for k,h in jsonread(D99/'final.json')['files'].items():check(ROOT/k,h)
    guard98()
def key60(x):return hashlib.sha256(('P4600/'+x).encode()).hexdigest()
def panel():
    guard()
    v=jsonread(D98/'panel.json')
    used=set(v['oldFamilies'])|{r['family'] for r in v['rows']}
    dev=panel96('dev')[0]
    old=dev+panel96('test')[0]
    need({r['family']for r in old}<=used,'families')
    q,ex=candidates();q=[a for pr in q for a in pr]+ex
    order=lambda v:hashlib.sha256(('4582/'+v).encode()).hexdigest()
    reserve={v['id']for v in q if not v['old']and int(order(v['genus'])[:8],16)%5==0}
    need(len(reserve)==41 and order('|'.join(sorted(reserve)))==jsonread(R82/'panel.json')['reserve'],'reserve')
    seen={v['id']for v in jsonread(P89/'pool.json')['rows']}|{v['id']for v in jsonread(R82/'panel.json')['plants']}
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'));enc=lambda s:tk.encode(s).ids
    bad=HUES+['violet','grey','cream','scarlet','lavender','gold','crimson','silver','azure','indigo','coral','ivory']
    catalog=list(csv.DictReader(SOURCE.open(encoding='utf-8-sig')))
    def names(z):return [(z['taxon'],'taxon')]+[(x[0],x[1])for x in json.loads(z['aliases'])]
    index=defaultdict(set)
    for z in catalog:
        for s,_ in names(z):index[s.strip().lower()].add(z['code'])
    def row(name,fam,code,form):
        if not re.fullmatch(r"[A-Za-z][A-Za-z .'-]+",name) or name!=name.strip() or len(name)<4 or any(w in name.lower()for w in bad):return
        token=enc(name)
        if not 2<=len(token)<=11:return
        texts=[p+name+s for p,s in frames];ids=[enc(x)for x in texts]
        if not all(enc(p)+token+enc(s)==x and len(enc(p))==5 and len(enc(s))==7 for (p,s),x in zip(frames,ids)):return
        return dict(id=code,family=fam,name=name,token=token,form=form,inputs=ids,texts=texts)
    pool=defaultdict(list)
    for d in dev:
        x=row(d['text'].split('\n')[2],d['family'],d['id'],d['form'])
        if x and x['id']not in reserve:pool[x['form'],len(x['token'])].append(x)
    out=[];miss=[];ids=set()
    for z in sorted(catalog,key=lambda u:key60(u['code'])):
        if z['ok']!='True' or z['altConflict']!='False' or z['partConflict']!='False' or z['color']not in HUES:continue
        if z['family'] in used|set('Pinaceae Cupressaceae Osmundaceae Thelypteridaceae Parkeriaceae Dicksoniaceae Taxaceae'.split()) or z['code']in reserve|ids:continue
        for name,typ in sorted(names(z),key=lambda a:key60(a[0])):
            if typ not in ('common','taxon') or len(index[name.lower()])!=1:continue
            u=row(name,z['family'],z['code'],int(typ=='common'))
            if not u:continue
            refs=[]
            for w in sorted(pool[u['form'],len(u['token'])],key=lambda x:key60(u['name']+'/'+x['name'])):
                if w['family']in {a['family']for a in refs} or w['id']==u['id'] or w['name'].lower()==u['name'].lower():continue
                refs.append(w)
                if len(refs)==3:break
            if len(refs)!=3:continue
            out.append(dict(target=u,refs=refs,gold=HUES.index(z['color']),old=z['code'] in seen,line=z['line']))
            ids.add(z['code']);break
        if z['code']not in ids:miss.append(z['code'])
    need(not ids&{u['id']for u in old+v['rows']},'species')
    print(len(out),len(set(u['target']['family']for u in out)),sum(u['old']for u in out),len(miss),sum(u['target']['form'] for u in out))
    return dict(panel=out,miss=miss,used=sorted(used),reserve=len(reserve),source=sha(SOURCE),frames=frames)
if __name__=='__main__':
    p=panel()
    if sys.argv[-1]=='freeze':
        D.mkdir(exist_ok=True)
        need(not (D/'panel.json').exists(),'exists')
        save(D/'panel.json',p)
        save(D/'seal.json',dict(time=clock(),panel=sha(D/'panel.json'),code=sha(Path(__file__)),protocol=sha(D/'protocol.md'),parent=parent))

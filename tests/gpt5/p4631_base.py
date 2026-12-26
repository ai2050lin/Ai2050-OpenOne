from p4627_cause import *
from collections import defaultdict
B=P/'p4631'
cases=P/'p4535/sources/local/cases.csv'
def key31(x):return hashlib.sha256(('4631/'+str(x)).encode()).hexdigest()
def reserved(g):return int(hashlib.sha256(('4582/'+g).encode()).hexdigest()[:8],16)%5==0
ban=r'oppos|oppon|altern|verticill|simplic|compound|simple|compos|pinnat|trifol|bifol|unifol|foliol|flav|virid|albi|purpur|aure|argente|nive|rubr|lute|rufa|caerul|cerul|rose|blanc|nigr|sanguin|coccin|viol|grise|alba|album|albu|color|white|yellow|blue|red|green|brown|purple|gray|orange|black|pink|gold|silver|scarlet|crimson|violet|azure|lavender|cinere|glauc|incarnat|fulv|pallid|fusc|ochr|ebony|chalk|cream|indigo|grey|coral|ivory|russet|bloom|flor'
ban+='|candid|argyr|leuc|amethyst|olivac|chlor|canesc|nival|nivos|varieg|carnea|virens|lilacin|aenea|tinctor|auric|chrys|erythr|xanth|cyan|caesi|ros[ae]|purp|saffron|lemon|snow|blush|copper|bronze|coal|rust|fire|pink|coral|peach|tan\\b'
def panels(enc):
    old=read(U/'design.json')
    prev={o['names'][0]for a in old['pairs']for o in a['objects']}
    aliases=defaultdict(set)
    rs=list(csv.DictReader(cases.open(encoding='utf-8-sig')))
    for r in rs:
        for n in [r['taxon']]+[v[0]for v in json.loads(r['aliases'])]:
            aliases[n.lower().strip()].add(r['code'])
    def ok(n):return 2<=len(enc(n))<=11 and not re.search(ban,n.lower())
    def scientific(n):return bool(re.fullmatch('[A-Z][a-z]+ [a-z-]+',n))and not reserved(n.split()[0]) and ok(n)
    choices=defaultdict(list)
    for r in rs:
        n=r['taxon']
        if n in prev or not scientific(n)or len(aliases[n.lower()])!=1 or r['ok']!='True'or r['partConflict']!='False'or r['altConflict']!='False'or r['color'] not in hues:continue
        if r['family']in 'Pinaceae Cupressaceae Osmundaceae Thelypteridaceae Parkeriaceae Dicksoniaceae Taxaceae'.split():continue
        alt=sorted({v for v,k,*_ in json.loads(r['aliases']) if k=='common' and v.strip()==v and re.fullmatch("[A-Za-z][A-Za-z .'-]{3,}",v)and ok(v)and len(aliases[v.lower()])==1 and not set(enc(n))&set(enc(v))},key=key31)
        choices[r['family'],n.split()[0],len(enc(n))].append(dict(names=[n],code=r['code'],truth=hues.index(r['color']),alt=alt,strong=r['strong']=='True'))
    found=defaultdict(list)
    for (fam,g,_),arr in choices.items():
        for a,b in combinations(arr,2):
            alts=[(x,y)for x in a['alt']for y in b['alt']if len(enc(x))==len(enc(y)) and not ((set(enc(x))|set(enc(y)))&(set(enc(a['names'][0]))|set(enc(b['names'][0]))))]
            same=a['truth']==b['truth']
            if not alts and same:continue
            fld='protect'if same else 'dual'if alts else 'single'
            z=[{k:o[k]for k in ['names','code','truth','strong']}for o in [a,b]]
            if alts:
                for ent,other in zip(z,min(alts,key=key31)):ent['names']=ent['names']+[other]
            z.sort(key=lambda o:key31(o['code']))
            found[fld].append(dict(panel=fld,group=fam,genus=g,objects=z))
    out=[];taken=set()
    for k,lim in [('dual',48),('single',76),('protect',18)]:
        used=set()
        for pair in sorted(found[k],key=lambda a:(-sum(z['strong']for z in a['objects']),key31(a))):
            if len(used)>=lim:break
            if pair['group']in used or pair['genus'] in taken:continue
            taken.add(pair['genus']);used.add(pair['group']);out.append(pair)
    data=defaultdict(set);files=[]
    for folder in ['NHNSW_2014_2','NHNSW_2023','NHNSW_2024','RBGV_2023']:
        path=nh/folder/'data.csv';files.append(path)
        for r in csv.DictReader(path.open(encoding='utf-8-sig')):
            if r['trait_name']in ['leaf_phyllotaxis','leaf_compoundness']:data[r['trait_name'],r['taxon_name']].add(r.get('value',r.get('trait_value')))
    for kind,tag,options in [('leaf_phyllotaxis','order',['alternate','opposite']),('leaf_compoundness','type',['simple','compound'])]:
        grouped=defaultdict(list)
        for (trait,n),v in data.items():
            if trait==kind and len(v)==1 and next(iter(v))in options and scientific(n):
                grouped[n.split()[0],len(enc(n))].append(dict(names=[n],truth=options.index(next(iter(v)))))
        used=set();cand=[]
        for (g,l),a in grouped.items():
            for x,y in combinations(a,2):
                if x['truth']!=y['truth']:
                    cand.append(dict(panel=tag,group=g,genus=g,objects=sorted([x,y],key=lambda z:key31(z['names']))))
        for r in sorted(cand,key=lambda a:(sum(z['names'][0]in prev for z in a['objects']),key31(a))):
            if r['group']not in used:used.add(r['group']);out.append(r)
    for r in out:r['seen']=sum(o['names'][0]in prev for o in r['objects'])
    # One frame of the archived P4627 training panel, including both orders and name forms.
    for j,r in enumerate(old['pairs'][2:40],2):
        out.append(dict(panel='fit',group=r['group'],old=j,objects=[dict(names=o['names'],truth=o['truth'][0])for o in r['objects']]))
    return out,files
def make():
    check_write(B,13<<30)
    assert not (B/'seal.json').exists()
    t0=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda n:t0.encode(n).ids
    pairs,ff=panels(enc)
    rows=[]
    for i,pair in enumerate(pairs):
        tag=pair['panel']
        for form in range(len(pair['objects'][0]['names'])):
            for pre in [0,1]:
                ks={'dual':[0,1,2],'fit':[0,1,2],'single':[0],'order':[2],'type':[3],'protect':[0]}[tag]
                for k in ks:
                    cue=('Target: 'if tag=='fit'else 'Query: ')+(['flower color','leaf color','leaf arrangement','leaf type']if tag=='fit'else ['flower colour','leaf colour','leaf arrangement','leaf type'])[k]
                    other='Record: plant profile'if tag=='fit'else 'Record: plant data'
                    a,b=(cue,other)if pre else(other,cue)
                    prefix='Guide\n'+a+'\nName\n';tail='\n'+b+'\nAnswer:'
                    for side,r in enumerate(pair['objects']):
                        name=r['names'][form]
                        ids=enc(prefix+name+tail)
                        assert ids==enc(prefix)+enc(name)+enc(tail) and len(enc(prefix))==9 and len(enc(tail))==8 and len(ids)<=28
                        rows.append(dict(pair=i,side=side,k=k,pre=pre,form=form,ids=ids,text=prefix+name+tail))
    assert all(len(a['ids'])==len(b['ids'])for a,b in zip(rows[::2],rows[1::2]))
    for tag in ['fit','dual','single','protect','order','type']:
        a=[r for r in pairs if r['panel']==tag]
        print(tag,len(a),'both new',sum(r.get('seen',2)==0 for r in a),'prompts',sum(pairs[x['pair']]['panel']==tag for x in rows))
    cols=codes()+[enc(' simple'),enc(' compound')]
    assert cols[-2:]==[[4285],[23628]]
    write(B/'design.json',dict(pairs=pairs,rows=rows,cols=cols,exclude=ban))
    if len(sys.argv)<2:return
    assert sha(U/'final.json')=='2ad2d4ed73077419856723c195d366718cb249b934042085e99e53e4e0539067'
    for k,v in read(U/'final.json')['files'].items():assert sha(ROOT/k)==v,k
    assert sha(cases)=='274071d21803b8173d088a777e0accfcf265dc29b5fca0a40b21ba0651560b64'
    seal={k:v for k,v in read(U/'seal.json').items()if 'Qwen3-14B'in k}
    assert len(seal)>10
    for f in ff+[U/'final.json',U/'seal.json',U/'design.json',cases,B/'protocol.md',B/'design.json',Path(__file__),Path(engine.__file__),Path(s.__file__),P/'p4609/qwen.json',P/'p4619/words.json']:
        seal[str(f.relative_to(ROOT))]=sha(f)
    for k,v in seal.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==v
    write(B/'seal.json',seal)
def start31(fn):
    def run0():
        path=s.out/'plan.json';p=read(path);p['scripts']={f.name:sha(f)for f in B.parent.parent.glob('p4631*.py')};write(path,p)
        for k,v in read(B/'seal.json').items():
            if 'model-' not in k:assert sha(ROOT/k)==v,k
        d=read(B/'design.json');s.cols=d['cols'];s.init_scores();fn(d)
    engine.B=B;engine.start(run0)
def valid(tag):
    f=B/tag
    assert read(f/'plan.json')['seal']==sha(B/'seal.json')
    for k,v in read(f/'done.json').items():assert sha(f/k)==v
    return f
if __name__=='__main__':make()

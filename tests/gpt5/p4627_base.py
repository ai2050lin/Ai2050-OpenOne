from p4625_base import *
import collections,csv,re
U=P/'p4627'
nh=P/'plant_part_color_material_v1/upstream/data'
us=P/'p4464/source/plants.csv'
hues='black blue brown gray green orange pink purple red white yellow'.split()
def h(x):return hashlib.sha256(('4627/'+str(x)).encode()).hexdigest()
def codes():
    return read(P/'p4609/qwen.json')['colors']+read(P/'p4619/words.json')['ids'][-2:]
def prepare():
    check_write(U,22<<30)
    assert not (U/'seal.json').exists()
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    enc=lambda a:tok.encode(a).ids
    pool=read(V/'pool.json')
    files=[V/'pool.json',us,P/'p4619/words.json',P/'p4609/qwen.json',Y/'final.json',Y/'seal.json',P/'p4626/README.md']
    groups=collections.defaultdict(list)
    def add0(panel,group,names,truth,ref):
        if any(not 2<=len(enc(n))<=11 for n in names):return
        groups[panel,group,tuple(len(enc(n))for n in names)].append(dict(names=names,truth=truth,ref=ref))
    for r in pool:add0('alias',r['family'],r['names'],[r['gold'],None,None],r['id'])
    vals=collections.defaultdict(set)
    for folder in ['NHNSW_2014_2','NHNSW_2023','NHNSW_2024','RBGV_2023']:
        f=nh/folder/'data.csv';files.append(f)
        with f.open(encoding='utf-8-sig')as fd:
            for r in csv.DictReader(fd):
                if r['trait_name']=='leaf_phyllotaxis':vals[r['taxon_name']].add(r.get('value',r.get('trait_value')))
    def valid(n):return re.fullmatch('[A-Z][a-z]+ [a-z-]+',n) and int(hashlib.sha256(('4582/'+n.split()[0]).encode()).hexdigest()[:8],16)%5!=0
    for n,v in vals.items():
        if valid(n)and len(v)==1 and v<={'alternate','opposite'}:
            add0('order',n.split()[0],[n],[None,None,int('opposite'in v)],n)
    already={z['names'][0]for z in pool}
    with us.open(encoding='utf-8-sig')as fd:
        for r in csv.DictReader(fd):
            n=' '.join(r['scientific_name'].split()[:2])
            a=r['Flower Color'].lower();b=r['Foliage Color'].lower()
            if valid(n) and r['rank'].lower()=='species' and a in hues and b in hues and n not in already:
                add0('two',r['family'],[n],[hues.index(a),hues.index(b),None],r['symbol'])
    best={}
    for (panel,fam,lens),rs in groups.items():
        for a,b in combinations(sorted(rs,key=lambda r:h(r['ref'])),2):
            if a['names'][0]==b['names'][0]:continue
            same=a['truth']==b['truth']
            key0=(same if panel!='alias' else not same,a['names'][0].split()[0]!=b['names'][0].split()[0],h([a,b]))
            if (panel,fam)not in best or best[panel,fam][0]>key0:
                best[panel,fam]=(key0,[a,b])
    rr=[]
    used=set()
    for panel,lim in [('alias',48),('order',40),('two',36)]:
        pairs=[(f,b)for (p,f),(k,b)in best.items()if p==panel]
        pairs.sort(key=lambda x:(panel=='order'and x[1][0]['truth']==x[1][1]['truth'],h(x[0])))
        sub=[]
        for fam,pair in pairs:
            if any(a['names'][0] in used for a in pair) or len(sub)>=lim:continue
            used.update(a['names'][0]for a in pair)
            sub.append(dict(panel=panel,group=fam,objects=pair))
        print(panel,len(sub),Counter(tuple(z['truth'])for r in sub for z in r['objects']),sum(r['objects'][0]['truth']!=r['objects'][1]['truth']for r in sub))
        for j,z in enumerate(sub):
            z['fold']=j%4
            z['pilot']=j<2
            rr.append(z)
    rows=[]
    for i,pair in enumerate(rr):
        for form in range(len(pair['objects'][0]['names'])):
            for frame in [0,1]:
                for pre in [0,1]:
                    for k,attr in enumerate([['flower color','leaf color','leaf arrangement'],['flower colour','leaf colour','leaf arrangement']][frame]):
                        cue=['Target: ','Trait: '][frame]+attr
                        neutral=['Record: plant profile','Record: plant details'][frame]
                        before,after=(cue,neutral) if pre else (neutral,cue)
                        prefix='Guide\n'+before+'\nName\n'
                        tail='\n'+after+'\nAnswer:'
                        for j,a in enumerate(pair['objects']):
                            name=a['names'][form];text=prefix+name+tail;ids=enc(text)
                            assert ids==enc(prefix)+enc(name)+enc(tail)and len(enc(prefix))==9 and len(enc(tail))==8
                            rows.append(dict(pair=i,side=j,form=form,frame=frame,pre=pre,k=k,text=text,ids=ids,truth=a['truth'][k]))
    assert all(len(a['ids'])==len(b['ids']) for a,b in zip(rows[::2],rows[1::2]))
    print('rows',len(rows))
    write(U/'design.json',dict(pairs=rr,rows=rows,cols=codes()))
    assert sha(Y/'final.json')=='6fbe7900ad48c4a6de3c34cb5b742b29b160cad76a1fb7debd59273ddc4f28a6'
    hist=read(Y/'seal.json')
    seal={k:v for k,v in hist.items()if 'Qwen3-14B' in k}
    assert len(seal)>10
    for f in files+[U/'design.json',U/'protocol.md',Path(__file__),Path(__file__).with_name('p4609_stream.py'),Path(engine.__file__)]:
        k=str(f.relative_to(ROOT));seal[k]=sha(f)
        if k in hist or f.relative_to(ROOT).as_posix()in hist:assert seal[k]==hist.get(k,hist.get(f.relative_to(ROOT).as_posix()))
    for k,v in seal.items():
        if 'model-' in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==v,k
    write(U/'seal.json',seal)
def start27(fn):
    def run():
        d=read(U/'design.json')
        for k,v in read(U/'seal.json').items():
            if 'model-' not in k:assert sha(ROOT/k)==v,k
        f=s.out/'plan.json';b=read(f)
        b['p27']={p.name:sha(p)for p in U.parent.parent.glob('p4627*.py')};write(f,b)
        s.cols=d['cols'];s.init_scores()
        fn(d)
    engine.B=U;engine.start(run)
def verify27(tag):
    b=U/tag
    assert read(b/'plan.json')['seal']==sha(U/'seal.json')
    for k,v in read(b/'done.json').items():assert sha(b/k)==v
    return b
if __name__=='__main__':prepare()
